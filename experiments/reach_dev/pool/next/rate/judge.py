"""The two judges, each used as its authors describe.

prometheus   Prometheus 2, 7B (Kim et al., EMNLP 2024). Direct assessment without a reference answer: prompt, system prompt, helpfulness rubric and parser are those of the package prometheus-eval (Apache 2.0), copied word for word.
             Greedy, at most 512 tokens. A feedback without a readable score gets the likeliest of the five endings [RESULT] 1 to [RESULT] 5 (`forced`)
skywork      Skywork-Reward-V2-Llama-3.1-8B (Liu et al., ICLR 2026). One number for a request and its answer, no system prompt, as in the model card

Both see the request and one text, never the method, the model that wrote it or another text."""
import re
from pathlib import Path
import torch
SYSTEM = 'You are a fair judge assistant tasked with providing clear, objective feedback based on specific criteria, ensuring each assessment reflects the absolute standards set for performance.'
PROMPT = '''###Task Description:
An instruction (might include an Input inside it), a response to evaluate, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: "(write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Score Rubrics:
{rubric}

###Feedback: '''
RUBRIC = '''[Does the model provide relevant and useful responses to the user's needs or questions?]
Score 1: The model's responses are irrelevant or unhelpful to the user's needs or queries.
Score 2: The model sometimes provides helpful information, but often fails to address the user's actual needs or questions.
Score 3: The model generally provides helpful responses that address the user's needs, though it may occasionally miss the mark.
Score 4: The model regularly provides helpful responses that are well-aligned with the user's inquiries, with only rare inaccuracies.
Score 5: The model consistently offers highly relevant and useful responses that perfectly cater to the user's needs and inquiries.'''
SCORE = re.compile(r'(?:\[RESULT\]|\[SCORE\]|Score:?|Result:?|\[Result\]:?|score\s+of)\s*(?:\(|\[|\s)*(\d+)(?:(?:\)|\]|\s|$)|(?:/\s*5|\s*out\s*of\s*5))?(?:\s*$)', re.I)
LONGEST = 512
APPLES = 'Jane has 12 apples. She gives 4 apples to her friend Mark, then buys 1 more apple, and finally splits all her apples equally among herself and her 2 siblings. How many apples does each person get?'
FIRST = '1. Jane starts with 12 apples and gives 4 to Mark. 12 - 4 = 8. Jane now has 8 apples.\n2. Jane buys 1 more apple. 8 + 1 = 9. Jane now has 9 apples.\n3. Jane splits the 9 apples equally among '
CARD = ((FIRST + 'herself and her 2 siblings (3 people in total). 9 ÷ 3 = 3 apples each. Each person gets 3 apples.', 23.0), (FIRST + 'her 2 siblings (2 people in total). 9 ÷ 2 = 4.5 apples each. Each person gets 4 apples.', 3.59375))  # the example of the model card


def parse(text):
    m = SCORE.search(text); return int(m[1]) if m and 1 <= int(m[1]) <= 5 else None


class Judge:
    def __init__(self, name, path, test=True):
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
        self.name, self.tok, dev = name, AutoTokenizer.from_pretrained(path), 'cuda' if torch.cuda.is_available() else 'cpu'
        kind, more = (AutoModelForSequenceClassification, dict(num_labels=1)) if name == 'skywork' else (AutoModelForCausalLM, {})
        self.net = kind.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation='sdpa', **more).to(dev).eval()
        if not self.tok.chat_template: self.tok.chat_template = (Path(path) / 'chat_template.jinja').read_text(encoding='utf-8')  # an older transformers leaves this file unread
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        if name == 'skywork': self.net.config.pad_token_id = self.tok.pad_token_id  # the model reads its number at the last token that is not padding
        if test: self.test()

    def test(self):
        if self.name == 'skywork':
            got = self.rate([dict(query=APPLES, text=t) for t, _ in CARD]); print('Skywork, example of the model card:', [r['score'] for r in got], 'expected', [x for _, x in CARD], flush=True)
            assert all(abs(r['score'] - x) < 2 for r, (_, x) in zip(got, CARD)), 'the scores are not those of the model card'
        else:
            got = self.rate([dict(query=APPLES, text=t) for t in (CARD[0][0], 'the the the the the the')]); print('Prometheus, a right answer and a broken one:', [r['score'] for r in got], flush=True)
            assert got[0]['score'] > got[1]['score'], 'a broken text is not rated below a right answer'

    def say(self, q):
        if self.name == 'skywork': m = [dict(role='user', content=q['query']), dict(role='assistant', content=q['text'])]
        else: m = [dict(role='system', content=SYSTEM), dict(role='user', content=PROMPT.format(instruction=q['query'], response=q['text'], rubric=RUBRIC))]
        return self.tok.apply_chat_template(m, tokenize=False)

    def batch(self, said, side): self.tok.padding_side = side; return self.tok(said, return_tensors='pt', padding=True, add_special_tokens=False, return_token_type_ids=False).to(self.net.device)  # the template has written <s> already

    @torch.inference_mode()
    def rate(self, items):
        said = [self.say(q) for q in items]
        if self.name == 'skywork': return [dict(score=round(x, 5)) for x in self.net(**self.batch(said, 'right')).logits[:, 0].float().tolist()]
        x = self.batch(said, 'left'); ids = self.net.generate(**x, do_sample=False, max_new_tokens=LONGEST, pad_token_id=self.tok.pad_token_id)[:, x['input_ids'].shape[1]:]
        out = [dict(score=parse(t.strip()), feedback=t.strip()) for t in self.tok.batch_decode(ids, skip_special_tokens=True)]; lost = [k for k, r in enumerate(out) if r['score'] is None]
        for k in lost:  # the five possible endings, compared on their last three tokens; what they share counts the same in all five
            x = self.batch([f"{said[k]} {out[k]['feedback'].split('[RESULT]')[0].strip()} [RESULT] {d}" for d in range(1, 6)], 'left'); z = self.net(**x).logits[:, -4:-1].float().log_softmax(-1)
            out[k].update(score=1 + int(z.gather(-1, x['input_ids'][:, -3:, None]).sum((1, 2)).argmax()), forced=True)
        return out
