# Chat LLM with tools, from scratch: design

Status: approved 2026-12-05. Replaces the remaining stages of the
earlier 14-stage roadmap. Items marked **(proposed)** were filled in by
Claude and can be changed.

## Intent

A small encoder-decoder transformer, built by hand, that holds a short, narrow
conversation in a dry, dark voice and calls tools when the conversation needs
one. It has to handle
messy input without breaking, and every part of it has to be something I can
defend in an interview.

## Goals

- My own array engine on NumPy trains the real model.
- A PyTorch version, written by me, in its own folder, used only as a baseline.
- Modular code with tests, in the shape of a serious open-source repo.
- Resilience engineering met while building, each with a test that proves it.
- I understand the theory of a part before I code it.

## Non-goals

- Open-ended chat or general knowledge. It should say when something is beyond it.
- Vector search and cloud deployment until the core works. **(proposed)**
- Multi-GPU training.

## Anti-goals

- Claude writing the implementation.
- PyTorch leaking into the main package.
- A feature listed as done without a test or a measured number.

## Constraints

- The development machine has no NVIDIA GPU, and the installed PyTorch is
  CPU only. Python 3.12, NumPy 1.26.
- Target size is roughly 3 to 10 million parameters, so real training needs a
  free or rented GPU through CuPy. Development and tests run on CPU.
- No deadline.

## Approaches

| Option | Trade-off |
|---|---|
| **Own array engine on NumPy, GPU through CuPy (picked)** | Fully mine and defensible. Slower than PyTorch, and the GPU is not local |
| NumPy on CPU only | Simplest, too slow for chat-sized training |
| Keep the scalar engine | Purest, too slow to train a model that can do the job |

On what the model does: narrow chat plus tools (picked) over general chat from
scratch (needs far more data and compute) and fine-tuning an open model (the
weights would not be mine).

Encoder-decoder was my choice. Most current chat models are decoder-only; the
blocks here are shared, so a decoder-only variant stays cheap to try.

## Flow

```
"remind me at 5pm to call mom"
   |
 [guard]        empty? too long? junk?  -> fixed refusal, model never runs
   |
 [memory]       recent turns, oldest dropped first when over the limit
   |
 [tokenizer]    text -> ids
   |
 [encoder]      reads the whole request at once
   |
 [decoder]      writes one token at a time, looking back at the encoder
   |
 [decoding]     chat text is sampled; inside a tool call, JSON rails apply
   |
 [runtime]      runs the tool: timeout, retry, circuit breaker
   |
 call:  {"tool": "set_reminder", "args": {"time": "17:00", "text": "call mom"}}
 reply: "Done. 5pm. She'll think you remembered on your own."
```

## Tools **(proposed)**

`set_reminder`, `get_weather`, `add_item`, `calculate`, plus two outcomes
that are not tools: `ask_user` (something is missing) and `no_tool`
(unsupported or refused). Tools run against local fakes that can be told to
fail, so failure tests are repeatable.

## Personality

Dry, dark humor.

- The voice runs through every reply. A joke never changes a tool call.
- Dark about life, deadlines and the model itself. Never about groups of
  people. **(proposed)**
- If a request shows distress or self-harm, no joke: a plain, kind line
  pointing to help. **(proposed)**
- A model this small will mostly recombine lines it saw in training. The
  reply bank is part of the dataset, and I do not claim it invents jokes.

## Layout **(proposed)**

```
tinyllm/
  engine/      Tensor, ops, backward
  nn/          linear, layernorm, attention, blocks, transformer
  tokenizer/   BPE
  data/        schemas, generation, cleaning, splits
  train/       loss, AdamW, schedule, checkpoints
  infer/       KV cache, sampling, JSON rails
  chat/        turn format, conversation memory
  runtime/     guard, tools, retries, breaker, queue
  evals/       test sets, scoring
baseline_torch/   PyTorch twin, imports only data/ and evals/
lessons/         one teaching notebook per batch
tests/
docs/
```

The current folders stay untouched as references until their code has moved.

## Milestones

| # | Part | Done when |
|---|---|---|
| 1 | Array engine | Gradients match numerical checks and the scalar engine |
| 2 | Layers and attention | Matches `attention.py` outputs; shape and mask tests pass |
| 3 | Encoder-decoder | Overfits 32 examples to near zero loss |
| 4 | Data | Versioned splits, no duplicates across train and test |
| 5 | Training | Resume after a kill gives the same loss curve |
| 6 | PyTorch baseline | Same data and scoring; table of accuracy, speed, memory |
| 7 | Inference | Cached and uncached outputs identical; calls always valid JSON |
| 8 | Chat and tool runtime | Multi-turn tests and fault-injection tests pass |
| 9 | Serving and evals | Load test, traces, CI blocks a score drop |

Before milestone 3, time one training step at the target size on the chosen GPU
and pick the final size from that. CuPy support is part of milestone 1: the
engine takes the array library as a swap, and tests run on both when a GPU is
present. **(proposed)**

## Quality bar **(proposed, revisit after the baseline exists)**

- Valid JSON: 100% with rails on. Also report the rate with rails off.
- Correct tool and arguments on held-out requests: 85% or better.
- Separate scores for clean, typo, multi-call, missing-detail, unsupported
  and hostile requests.
- No input crashes the service.
- Chat scores: stays on topic, uses information from earlier turns, and admits
  what it cannot do. Judged on a hand written conversation set.

## Data **(proposed)**

Multi-turn conversations in the chosen voice, with tool calls inside them.
Generated from templates and varied to avoid repetition, plus simple public
text for pretraining if its terms allow, and a hand written test set that never
touches training. This is expected to be the biggest job. Public datasets such as xLAM
use their own tools and carry usage terms to check first.

## How each batch is taught

Each batch is one teaching notebook, `lessons/NN_topic.ipynb`, with the theory
next to cells I can run and change.

1. **Theory** in short plain cells, with a picture of the data moving through.
2. **Worked example** with real small numbers, printing every shape.
3. **Play cells**: inputs I can edit, then rerun to see how shapes and values
   change.
4. **Target cells**: for any new input, show the expected output of the
   function I am about to write. Expected values come from library calls
   (NumPy, or PyTorch as an answer checker), so they don't show my solution.
5. **Check**: I answer a question before any code. A miss means another angle.
6. **Steps**: numbered coding steps, naming the file, what calls it, and the
   input and output shapes. Any new Python or NumPy idiom gets its own cell.
7. **Spec and tests** from Claude, failing.
8. **I write the code** in the `.py` module. The notebook reloads it, so I can
   call my function on new data and compare it with the expected output side
   by side. Hint first, then the answer if I ask.
9. **Review**, then I explain it back in a few sentences.

One concept per notebook. Claude runs every notebook top to bottom before
handing it over; cells that need my unwritten function say so instead of
crashing. PyTorch appears in notebooks only as the checker and never inside
`tinyllm/`.

## Left to the builder

Function names, exact signatures, hyperparameters and test details are set
batch by batch.
