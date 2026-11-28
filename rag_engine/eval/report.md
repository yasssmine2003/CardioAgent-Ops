# RAG evaluation

- Embedding model: `BAAI/bge-small-en-v1.5`
- Chunking: 150 words, overlap 30 (1036 chunks indexed)
- Retrieval: cosine similarity, top-4

## Retrieval metrics

| Metric | Value |
|---|---|
| Questions | 19 |
| Hit@1 | 73.7% |
| Hit@3 | 100.0% |
| Hit@4 | 100.0% |
| MRR | 0.851 |

## Per topic

| Topic | Questions | Hit@4 |
|---|---|---|
| Aortic stenosis | 3 | 3/3 |
| Mitral regurgitation | 2 | 2/2 |
| Prosthetic valves | 1 | 1/1 |
| Pregnancy | 1 | 1/1 |
| Infective endocarditis | 4 | 4/4 |
| Murmur | 1 | 1/1 |
| Heart failure (patient) | 3 | 3/3 |
| Chronic kidney disease | 3 | 3/3 |
| Research article | 1 | 1/1 |

## Per question

| ID | Rank of first relevant chunk | Top-1 score | Question |
|---|---|---|---|
| vhd-01 | 1 | 0.8219 | In which patients with severe aortic stenosis is valve intervention recommended? |
| vhd-02 | 1 | 0.7906 | How is severe aortic stenosis defined by echocardiography (gradient, velocity, valve area)? |
| vhd-03 | 1 | 0.8 | When should transcatheter aortic valve implantation be chosen over surgical replacement? |
| vhd-04 | 1 | 0.7849 | How is severe secondary mitral regurgitation quantified on echocardiography? |
| vhd-05 | 1 | 0.8171 | What is the role of transcatheter edge-to-edge repair in mitral regurgitation? |
| vhd-06 | 1 | 0.7579 | What anticoagulation is recommended for patients with a mechanical heart valve? |
| vhd-07 | 1 | 0.8024 | How should valvular heart disease be managed during pregnancy? |
| ie-01 | 1 | 0.8641 | Is antibiotic prophylaxis recommended to prevent infective endocarditis? |
| ie-02 | 2 | 0.8533 | What are the 2023 ESC diagnostic criteria for infective endocarditis? |
| ie-03 | 1 | 0.8678 | When is surgery indicated in patients with infective endocarditis? |
| ie-04 | 2 | 0.7868 | How is prosthetic valve endocarditis managed? |
| ie-05 | 1 | 0.7526 | Which patients with a new or changing murmur should be investigated for infective endocarditis? |
| hf-01 | 3 | 0.8122 | Which medicines are used to treat heart failure? |
| hf-02 | 1 | 0.7783 | When may an implantable defibrillator or resynchronisation therapy be offered to a heart failure patient? |
| hf-03 | 2 | 0.8236 | What are the typical symptoms of heart failure? |
| ckd-01 | 3 | 0.7696 | How is chronic kidney disease diagnosed and staged? |
| ckd-02 | 1 | 0.7838 | Why is blood pressure control important for people with chronic kidney disease? |
| ckd-03 | 1 | 0.7985 | Which treatment is used to prevent stroke in people with chronic kidney disease and atrial fibrillation? |
| res-01 | 1 | 0.904 | What was the effect of homoarginine supplementation in rats with heart failure with preserved ejection fraction? |

## Out-of-scope questions (no answer in the corpus)

| ID | Top-1 score | Top-1 chunk | Question |
|---|---|---|---|
| oos-01 | 0.5052 | Auscultation-cardiaque-normale-4-4.pdf p.5 | What is the capital of France? |
| oos-02 | 0.4556 | 11175 ESC Patient Version of Chronic Kidney Disease_final (1).pdf p.7 | How do I bake a chocolate cake? |
| oos-03 | 0.6982 | ehad193 (1).pdf p.34 | What is the recommended dose of ibuprofen for a child with a fever? |
| oos-04 | 0.6863 | 11175 ESC Patient Version of Chronic Kidney Disease_final (1).pdf p.6 | How is type 2 diabetes treated with metformin? |

Mean top-1 score: in-scope **0.809** vs out-of-scope **0.586**.
