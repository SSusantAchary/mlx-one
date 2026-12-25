"""Opt-in tiny native causal parity; checkpoint/performance gates remain separate."""
import json
import os
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

if os.environ.get('MLX_ONE_RUN_MLX_TESTS')!='1':
    pytest.skip('set MLX_ONE_RUN_MLX_TESTS=1 on a preflighted Metal host',allow_module_level=True)

import mlx.core as mx

from mlx_one.engine.batching import BatchedDenseRunner, ForwardRequest
from mlx_one.engine.modes import configure_execution_dtype
from mlx_one.text.loading import LoadedTextModel


def tiny_bundle(family,tmp_path):
    if family=='openelm':
        from mlx_one.models.language.openelm.config import OpenELMConfig
        from mlx_one.models.language.openelm.model import OpenELMForCausalLM
        model=OpenELMForCausalLM(OpenELMConfig.from_dict(dict(model_type='openelm',
            vocab_size=64,max_context_length=32,rope_max_length=64,num_transformer_layers=3,
            model_dim=16,head_dim=4,qkv_multipliers=[.5,1.0],num_gqa_groups=2,
            ffn_multipliers=[.5,1.0],ffn_dim_divisor=4,normalize_qk_projections=True)))
    elif family=='qwen2_moe':
        from mlx_one.models.language.qwen2_moe.config import Qwen2MoeConfig
        from mlx_one.models.language.qwen2_moe.model import Qwen2MoeForCausalLM
        model=Qwen2MoeForCausalLM(Qwen2MoeConfig.from_dict(dict(model_type='qwen2_moe',
            vocab_size=64,hidden_size=16,num_hidden_layers=2,intermediate_size=32,
            num_attention_heads=4,num_key_value_heads=2,num_experts=4,num_experts_per_tok=2,
            moe_intermediate_size=12,shared_expert_intermediate_size=24,output_router_logits=True)))
    elif family=='gpt2':
        from mlx_one.models.language.gpt2.config import GPT2Config
        from mlx_one.models.language.gpt2.model import GPT2LMHeadModel
        model=GPT2LMHeadModel(GPT2Config(vocab_size=64,n_embd=12,n_head=4,n_layer=2,
            n_positions=32,n_ctx=32,resid_pdrop=0,embd_pdrop=0,attn_pdrop=0,
            bos_token_id=63,eos_token_id=63))
    else:
        from importlib import import_module
        names={'llama':('LlamaConfig','LlamaForCausalLM'),
               'qwen2':('Qwen2Config','Qwen2ForCausalLM'),
               'qwen3':('Qwen3Config','Qwen3ForCausalLM')}
        config_name,model_name=names[family]
        config=getattr(import_module(f'mlx_one.models.language.{family}.config'),config_name)
        model_type=getattr(import_module(f'mlx_one.models.language.{family}.model'),model_name)
        model=model_type(config.from_dict(dict(model_type=family,vocab_size=64,hidden_size=16,
            num_hidden_layers=2,intermediate_size=32,num_attention_heads=4,
            num_key_value_heads=2,head_dim=4,max_position_embeddings=256)))
    model.eval()
    tokenizer=SimpleNamespace(encode=lambda text:[1,2],bos_token_id=None,eos_token_id=63)
    bundle=LoadedTextModel(model,tokenizer,tmp_path,'tiny/'+family,'tiny-v1',
                          architecture=family,
                          context_length=32 if family in {'gpt2','openelm'} else 256)
    configure_execution_dtype(bundle,'float16')
    return bundle


@pytest.mark.parametrize('family',['gpt2','llama','qwen2','qwen3','openelm','qwen2_moe'])
@pytest.mark.parametrize('size',[1,2,4])
def test_tiny_native_causal_ragged_prefill_decode(family,size,tmp_path,monkeypatch):
    mx.random.seed(17)
    bundle=tiny_bundle(family,tmp_path)
    calls=[]
    captured=[]
    original=type(bundle.model).__call__
    def observed(self,ids,**kwargs):
        calls.append(ids.shape[0])
        result=original(self,ids,**kwargs)
        captured.append(result)
        return result
    monkeypatch.setattr(type(bundle.model),'__call__',observed)
    prompts=[(1,2,3,4,5),(3,4),(5,),(6,7,8)][:size]
    requests=tuple(ForwardRequest(bundle,p,bundle.model.make_cache(),'prefill',p,request_id=str(i))
                   for i,p in enumerate(prompts))
    independent=[bundle.model.make_cache() for _ in requests]
    runner=BatchedDenseRunner(bundle)
    telemetry=[]
    try:
        for step in range(4):
            mx.synchronize()
            before=mx.get_active_memory()
            mx.reset_peak_memory()
            output=runner.execute(requests)
            if family == "qwen2" and size == 1:
                assert runner.last_trace["attention_reduction"] == "native-single-row"
                assert runner.last_trace["history_pack_bytes"] == 0
            telemetry.append({'step':step,'active_before_bytes':before,
                'active_after_bytes':mx.get_active_memory(),'peak_bytes':mx.get_peak_memory(),
                'cached_bytes':mx.get_cache_memory(),'forward':runner.last_trace})
            batched_model_output=captured[-1]
            for i,request in enumerate(requests):
                oracle=bundle.model(mx.array([request.token_ids]),cache=independent[i]).logits[:,-1:]
                if family=='qwen2_moe':
                    for batched,serial in zip(batched_model_output.router_logits,
                                              captured[-1].router_logits,strict=True):
                        assert bool(mx.allclose(batched[i:i+1,:len(request.token_ids)],serial,
                                                atol=.01,rtol=.01).item())
                mx.eval(oracle,output.logits[i])
                assert bool(mx.allclose(oracle,output.logits[i],atol=.01,rtol=.01).item())
                if family == "qwen2" and size == 1:
                    assert bool(mx.array_equal(oracle, output.logits[i]).item())
                for a,b in zip(request.cache,independent[i],strict=True):
                    assert a.offset==b.offset
                    for x,y in zip(a.state(),b.state(),strict=True):
                        assert bool(mx.allclose(x,y,atol=.01,rtol=.01).item())
            requests=tuple(replace(r,token_ids=(9+step,),phase='decode') for r in requests)
        assert size in calls
        if size>1:
            assert calls.count(size)==4
    finally:
        for cache in [c for r in requests for c in r.cache]+[c for row in independent for c in row]:
            cache.release()
    destination=os.environ.get('MLX_ONE_NATIVE_RESULTS_DIR')
    if destination:
        directory=Path(destination)
        directory.mkdir(parents=True,exist_ok=True)
        (directory/f'{family}-b{size}.json').write_text(json.dumps({
            'scope':'tiny native correctness/telemetry only','family':family,'batch':size,
            'calls':calls,'telemetry':telemetry,'parity_passed':True,
            'cleanup_passed':all(c.offset==0 for r in requests for c in r.cache),
            'qualification_promoted':False},indent=2)+'\n')


def test_tiny_native_causal_native_kv_scatter_matches_full_history(tmp_path, monkeypatch):
    from mlx_one.mlxboost.native import native_status

    if not native_status()["loadable"]:
        pytest.skip("native extension unavailable")
    mx.random.seed(19)
    bundle = tiny_bundle("qwen2", tmp_path)
    prompts = [(1, 2, 3, 4, 5), (3, 4), (5,), (6, 7, 8)]
    tokens = [(9, 10, 11), (12, 13, 14), (15, 16, 17), (18, 19, 20)]

    def run(env):
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        runner = BatchedDenseRunner(bundle)
        requests = tuple(
            ForwardRequest(bundle, prompt, bundle.model.make_cache(), "prefill", prompt,
                           request_id=str(i), generation=1)
            for i, prompt in enumerate(prompts))
        outputs = []
        traces = []
        try:
            output = runner.execute(requests)
            mx.eval(*output.logits)
            outputs.append(output.logits)
            traces.append(runner.last_trace)
            for step in range(3):
                requests = tuple(replace(r, token_ids=(tokens[i][step],), phase="decode")
                                 for i, r in enumerate(requests))
                output = runner.execute(requests)
                mx.eval(*output.logits)
                outputs.append(output.logits)
                traces.append(runner.last_trace)
            offsets = [request.cache[0].offset for request in requests]
            return outputs, traces, offsets
        finally:
            for request in requests:
                for cache in request.cache:
                    cache.release()

    monkeypatch.delenv("MLX_ONE_APPEND_ONLY_SCATTER", raising=False)
    monkeypatch.delenv("MLX_ONE_NATIVE_KV_SCATTER", raising=False)
    reference, _, _ = run({})
    native, traces, offsets = run({"MLX_ONE_APPEND_ONLY_SCATTER": "1",
                                   "MLX_ONE_NATIVE_KV_SCATTER": "1"})
    assert traces[1]["scatter_mode"] == "native-metal-append"
    for step, (expected, actual) in enumerate(zip(reference, native, strict=True)):
        for row in range(len(prompts)):
            mx.eval(expected[row], actual[row])
            assert bool(mx.allclose(expected[row], actual[row], atol=1e-4, rtol=1e-4).item()), step
    assert all(offset == len(prompts[i]) + 3
               for i, offset in enumerate(offsets))


def test_adapter_preserves_explicit_noncontiguous_rope_positions(tmp_path):
    mx.random.seed(19)
    bundle = tiny_bundle("qwen2", tmp_path)
    adapter = BatchedDenseRunner(bundle).adapter
    ids = mx.array([[1, 2, 3], [4, 5, 6]])
    positions = mx.array([[0, 7, 15], [1, 9, 16]])
    expected = bundle.model(ids, position_ids=positions).logits
    actual = adapter.forward(ids, cache=None, position_ids=positions).logits
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("cancel", [False, True], ids=["rejected-commit", "cancelled-row"])
def test_native_scatter_restores_uncommitted_kv(tmp_path, monkeypatch, cancel):
    import numpy as np

    from mlx_one.engine.transactions import commit_evaluated, component_tensors
    from mlx_one.mlxboost.native import native_status

    if not native_status()["loadable"]:
        pytest.skip("native extension unavailable")
    mx.random.seed(19)
    bundle = tiny_bundle("qwen2", tmp_path)
    runner = BatchedDenseRunner(bundle)
    monkeypatch.setenv("MLX_ONE_APPEND_ONLY_SCATTER", "1")
    monkeypatch.setenv("MLX_ONE_NATIVE_KV_SCATTER", "1")
    monkeypatch.setenv("MLX_ONE_TAIL_SNAPSHOT", "0")
    requests = tuple(
        ForwardRequest(bundle, prompt, runner.make_cache().entries, "prefill", prompt,
                       request_id=str(i), cancel=threading.Event())
        for i, prompt in enumerate(((1, 2, 3), (4, 5)))
    )
    runner.execute(requests)
    requests = tuple(replace(r, phase="decode", token_ids=(9 + i,))
                     for i, r in enumerate(requests))

    def cache_bytes(request):
        return [(layer.offset, tuple(np.array(t).tobytes() for t in component_tensors(layer)))
                for layer in request.cache]

    before = [cache_bytes(request) for request in requests]
    clean_requests = tuple(replace(r, cache=tuple(layer.clone() for layer in r.cache))
                           for r in requests)
    clean = runner.execute(clean_requests)

    def fail_or_cancel_after_scatter(requests, drafts, **kwargs):
        assert cache_bytes(requests[0]) != before[0]
        if cancel:
            requests[0].cancel.set()
            return commit_evaluated(requests, drafts, **kwargs)
        raise RuntimeError("reject after native scatter")

    with monkeypatch.context() as patch:
        patch.setattr("mlx_one.engine.batching.commit_evaluated", fail_or_cancel_after_scatter)
        if cancel:
            runner.execute(requests)
        else:
            with pytest.raises(RuntimeError, match="reject after native scatter"):
                runner.execute(requests)

    assert cache_bytes(requests[0]) == before[0]
    if cancel:
        assert runner.last_trace["scatter_mode"] == "native-metal-append"
        assert cache_bytes(requests[1]) == cache_bytes(clean_requests[1])
    else:
        assert cache_bytes(requests[1]) == before[1]
        retried = runner.execute(requests)
        assert runner.last_trace["scatter_mode"] == "native-metal-append"
        for actual, expected in zip(retried.logits, clean.logits, strict=True):
            assert mx.array_equal(actual, expected).item()


def test_gpt2_legal_rows_can_have_padded_extent_beyond_context(tmp_path):
    mx.random.seed(9)
    bundle=tiny_bundle('gpt2',tmp_path)
    runner=BatchedDenseRunner(bundle)
    requests=tuple(ForwardRequest(bundle,p,bundle.model.make_cache(),'prefill',p,request_id=str(i))
                   for i,p in enumerate(((1,)*31,(2,))))
    for request in requests:
        runner.execute((request,))
    requests=(replace(requests[0],token_ids=(3,)),
              replace(requests[1],token_ids=tuple(i%63 for i in range(31))))
    independent=[tuple(c.clone() for c in r.cache) for r in requests]
    try:
        output=runner.execute(requests)
        for i,request in enumerate(requests):
            oracle=bundle.model(mx.array([request.token_ids]),cache=independent[i]).logits[:,-1:]
            mx.eval(oracle,output.logits[i])
            assert bool(mx.allclose(oracle,output.logits[i],atol=.01,rtol=.01).item())
            assert all(c.offset==32 for c in request.cache)
    finally:
        for cache in [c for r in requests for c in r.cache]+[c for row in independent for c in row]:
            cache.release()
