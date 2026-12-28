# Frozen unary transfer

Rates in percent. Only single, flip, invariant and invalid refer to primary prompts or pairs. Split columns require an entire quartet. Intervals resample templates 10,000 times. The last column is the paired difference from Phase 4b in percentage points.

| Run | Single | Flip | Invariant | Invalid | Matched | Primary [95% CI] | Depth | Language | Difference [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| phase pred | 50.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| fixed pred | 50.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| controls oracle | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 [100.00, 100.00] | 100.00 | 100.00 | 100.00 [100.00, 100.00] |
| controls first | 50.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| controls last | 50.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| controls majority | 50.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| controls query | 50.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| controls bag | 50.18 | 3.15 | 47.20 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| qwen pred | 57.25 | 21.35 | 52.30 | 0.00 | 14.60 | 15.20 [12.37, 17.97] | 7.40 | 7.80 | 15.20 [12.37, 17.97] |
| qwen forced | 57.27 | 20.95 | 52.50 | 0.00 | 13.80 | 14.70 [12.01, 17.32] | 7.20 | 9.20 | 14.70 [12.01, 17.32] |

## Four fixed placeholder embeddings

Of 4000 primary prompts, 0 predictions changed. 0 became incorrect and 0 became correct. Mean absolute logit gap change was 0.5446.

## Batched inference

* replay2 completed 6000 prompts in 369.3 s at batch size 24 (16.25 prompts/s). Peak PyTorch allocation was 3.47 GiB. Minimum sampled system availability was 46.19 GiB.
* hold completed 6000 prompts in 76.2 s at batch size 24 (78.79 prompts/s). Peak PyTorch allocation was 3.34 GiB. Minimum sampled system availability was 46.22 GiB.
* phase completed 10896 prompts in 198.4 s at batch size 24 (54.92 prompts/s). Peak PyTorch allocation was 0.89 GiB. Minimum sampled system availability was 48.06 GiB.
* fixed completed 10896 prompts in 42.7 s at batch size 24 (254.99 prompts/s). Peak PyTorch allocation was 0.87 GiB. Minimum sampled system availability was 48.03 GiB.
* qwen completed 10896 prompts in 956.3 s at batch size 32 (11.39 prompts/s). Peak PyTorch allocation was 20.68 GiB. Minimum sampled system availability was 36.82 GiB.
* All six CPU controls together took 69.4 µs at p95 per request, excluding fitting and file I/O.

## Disagreements

**primary-0000 / 0**  
All vax are fav. All fix are fek. All fav are nax. All tik are fav. All tik are tox. No lib is quiet. All tox are quiet. All nax are nup. All vax are lib. June is a vax. Sam is a vax. True or false: June is quiet?

Proof follows vax → lib → ¬quiet with answer **False**. Phase returned 'True'. Qwen (greedy) returned 'False'.

**primary-0001 / 0**  
All suk are box. All zum are vak. All fax are tix. All fux are nek. All vak are rough. No teb is rough. All fax are nab. All mev are tix. All nab are teb. All tix are fux. All mev are zum. Dana is a mev. Sam is a fax. True or false: Sam is rough?

Proof follows fax → nab → teb → ¬rough with answer **False**. Phase returned 'True'. Qwen (greedy) returned 'False'.

**primary-0002 / 0**  
All tax are lam. All zub are zom. All mem are tub. All puv are mem. No vek is warm. All lam are mux. All dup are zub. All tax are dup. All mux are vek. All box are sak. All lek are warm. All tub are lek. All puv are dup. Dana is a puv. Owen is a puv. True or false: Dana is warm?

Proof follows puv → mem → tub → lek → warm with answer **True**. Phase returned 'True'. Qwen (greedy) returned 'False'.

**primary-0003 / 1**  
All dib are dov. All sob are warm. All mik are dib. All sak are pev. All pev are mix. All vab are duk. All nax are sob. All nax are mik. No duk is warm. All vab are mik. Finn is a nax. Mira is a vab. True or false: Mira is warm?

Proof follows vab → duk → ¬warm with answer **False**. Phase returned 'True'. Qwen (greedy) returned 'False'.

**primary-0004 / 1**  
All bib are lex. All nim are mek. All buv are cold. All lex are teb. No fiv is cold. All vuv are zov. All zov are fiv. All vuv are lex. All teb are deb. All bib are duk. All duk are buv. All mek are bux. June is a vuv. Max is a bib. True or false: June is cold?

Proof follows vuv → zov → fiv → ¬cold with answer **False**. Phase returned 'True'. Qwen (greedy) returned 'False'.

**primary-0005 / 1**  
No suv is sour. All mex are sep. All pip are vek. All bev are mex. All bev are fuk. All som are tem. All fuk are som. All vop are sour. All tak are fuk. All vek are num. All fom are zup. All sep are vop. All zup are suv. All tak are fom. Dana is a bev. Knox is a bev. True or false: Knox is sour?

Proof follows bev → mex → sep → vop → sour with answer **True**. Phase returned 'True'. Qwen (greedy) returned 'False'.

**primary-0006 / 1**  
All fom are rup. All fev are div. All fux are rex. All zav are pop. All div are mev. All zav are fux. All mev are lom. No pop is warm. All rup are warm. All fom are fux. All rex are nok. Mira is a zav. Alice is a zav. True or false: Mira is warm?

Proof follows zav → pop → ¬warm with answer **False**. Phase returned 'True'. Qwen (greedy) returned 'False'.

**primary-0007 / 1**  
All lux are tuk. All rup are mik. All tuk are tax. All lov are sek. All lux are tok. All dop are rup. All dop are tok. No tax is rough. All tok are lex. All vub are vom. All lex are zix. All vom are lov. All mik are rough. Knox is a lux. Max is a lux. True or false: Max is rough?

Proof follows lux → tuk → tax → ¬rough with answer **False**. Phase returned 'True'. Qwen (greedy) returned 'False'.

**primary-0009 / 3**  
All mak are vab. All fap are zek. All zux are bav. No lum is kind. All vux are tov. All dom are lum. All bav are zav. All pix are fap. All dom are pix. All tov are kind. All vux are pix. All zav are mak. Sam is a dom. Alice is a dom. True or false: Alice is kind?

Proof follows dom → lum → ¬kind with answer **False**. Phase returned 'True'. Qwen (greedy) returned 'False'.

**primary-0013 / 1**  
All zak are pav. All rux are tep. All dem are zim. All dim are vav. All zim are tom. All pav are lab. All dim are rux. All lex are muv. All lab are sour. All vav are dem. All zak are vav. No tep is sour. June is a zak. Mira is a dim. True or false: Mira is sour?

Proof follows dim → rux → tep → ¬sour with answer **False**. Phase returned 'True'. Qwen (greedy) returned 'False'.

