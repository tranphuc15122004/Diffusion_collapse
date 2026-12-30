"""python -m experiments.reach_dev.pool.next.rate.test_rate folder      the judges on made-up models of a few thousand weights, and the scores on made-up ratings whose answer is known"""
import gzip, json, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForSequenceClassification, MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast
from experiments.reach_dev.pool.next.rate import data, judge as J, score
out = Path(sys.argv[1]); out.mkdir(parents=True); torch.manual_seed(0); size = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)
MISTRAL = "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}{{ ' [INST] ' + messages[0]['content'] + '\n\n' + m['content'] + ' [/INST]' }}{% endif %}{% endfor %}"
LLAMA = "{% for m in messages %}{{ '<h>' + m['role'] + '\n\n' + m['content'] | trim + '<e>' }}{% endfor %}"
for name, chat, cls, cfg in (('prometheus', MISTRAL, MistralForCausalLM, MistralConfig), ('skywork', LLAMA, LlamaForSequenceClassification, LlamaConfig)):
    abc = sorted(pre_tokenizers.ByteLevel.alphabet()); t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(abc)}, merges=[])); t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token='<s>', eos_token='</s>', pad_token='<p>', additional_special_tokens=['<h>', '<e>']); tok.chat_template = chat; tok.save_pretrained(out / name)
    cls(cfg(vocab_size=len(tok), pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, **size, **(dict(num_labels=1) if name == 'skywork' else {}))).save_pretrained(out / name)

items = [dict(query='Name a town.', text='Cairo.'), dict(query='Write a poem {about} rain.', text='Rain falls on the roof, and the {x} street is quiet now.'), dict(query='Why?', text='')]
k = J.Judge('skywork', out / 'skywork', test=False); k.net.float(); many, one = [r['score'] for r in k.rate(items)], [k.rate([q])[0]['score'] for q in items]; assert max(abs(a - b) for a, b in zip(many, one)) < 1e-3 and len(set(many)) == 3, (many, one)
try: k.test(); raise SystemExit('the example of the model card did not stop a wrong model')
except AssertionError as e: assert 'model card' in str(e)
p = J.Judge('prometheus', out / 'prometheus', test=False); p.net.float(); J.LONGEST = 12; said = p.say(items[1])
assert said.startswith('<s> [INST] You are a fair judge') and said.endswith('###Feedback:  [/INST]') and '{about}' in said and '{x}' in said and 'reference' not in said.lower() and said.count('Score 5:') == 1
got, alone = p.rate(items), [p.rate([q])[0] for q in items]; assert [r['score'] for r in got] == [r['score'] for r in alone] and all(r.get('forced') and 1 <= r['score'] <= 5 for r in got), (got, alone)
for q, r in zip(items, got):  # the likeliest ending, from whole sequences
    v = []
    for d in range(1, 6): ids = p.tok(f"{p.say(q)} {r['feedback'].split('[RESULT]')[0].strip()} [RESULT] {d}", return_tensors='pt', add_special_tokens=False)['input_ids']; v.append(p.net(ids).logits[0, :-1].log_softmax(-1).gather(-1, ids[0, 1:, None]).sum().item())
    assert 1 + v.index(max(v)) == r['score'], (v, r['score'])
for text, want in (('Good. [RESULT] 4', 4), ('Good. So the overall score is 4. [RESULT] 4', 4), ('Bad [RESULT] (2)', 2), ('Fine. Score: 3/5', 3), ('[RESULT] 7', None), ('It has 4 parts.', None), ('[RESULT] 4 and more', None)): assert J.parse(text) == want, text
print('judges: batches equal single texts, the readable and the forced score are right')

K = json.load(gzip.open(data.HERE / 'key.json.gz', 'rt')); T = [json.loads(l) for l in open(data.HERE / 'texts.jsonl')]; ours = {i for k, v in K.items() if '|twig|' in k for i in v}; theirs = {i for k, v in K.items() if '|twig|' not in k for i in v}; both = ours & theirs
rate = lambda t, j: 3.5 if t['id'] in ours - both else 3.  # ours half a point better, texts that both wrote equal to theirs
(out / 'r').mkdir(); (out / 'r/cells.jsonl').write_text(''.join(json.dumps(dict(model=j, data='texts', arm='rate', seed=0, id='b0', rates=[dict(id=t['id'], score=rate(t, j)) for t in T])) + '\n' for j in score.JUDGES))
r = score.main(out / 'r'); x = r['llada tlc_off32']['skywork']; assert .4 < x['gap'][0] <= .5 and x['win'][0] > 90 and r['llada srd']['skywork']['mean'] == 3 and r['dream det_post']['prometheus']['mean'] < r['dream det_post']['skywork']['mean'], x  # empty drafts of Det count as 1 for Prometheus only
print('scores: PASSED', len(both), 'texts written by TWIG and by another decoder')
