# git-semantic

[![Release](https://img.shields.io/github/v/release/yanxue06/git-semantic-search?style=flat-square)](https://github.com/yanxue06/git-semantic-search/releases)
[![GitHub Downloads](https://img.shields.io/github/downloads/yanxue06/git-semantic-search/total?style=flat-square&label=binary%20downloads)](https://github.com/yanxue06/git-semantic-search/releases)
[![Crates.io Downloads](https://img.shields.io/crates/d/git-semantic?style=flat-square&label=cargo%20installs)](https://crates.io/crates/git-semantic)
[![Crates.io](https://img.shields.io/crates/v/git-semantic?style=flat-square)](https://crates.io/crates/git-semantic)
[![License](https://img.shields.io/github/license/yanxue06/git-semantic-search?style=flat-square)](https://github.com/yanxue06/git-semantic-search/blob/main/LICENSE)

**Search your git history using natural language - find commits by what they mean, not just what they say.**

Both of these run against a fresh clone of [ripgrep](https://github.com/BurntSushi/ripgrep), 2,287 commits:

```console
$ git log --grep="large files"
139f186 crates/ignore: switch to depth first traversal
714ae82 Add `--max-filesize` option to cli
d06f84c Get rid of special mmap decision on Windows.

$ git sem search "searching very large files without loading them into memory"
🎯 Most Relevant Commits for: "searching very large files without loading them into memory"

1. ca058d7 - Add support for memory maps. (0.75 similarity)
   Author: Andrew Gallant, 2016-09-07 01:47:33 UTC

2. 139f186 - crates/ignore: switch to depth first traversal (0.70 similarity)
   Author: Andrew Gallant, 2020-04-18 15:33:03 UTC

3. 6b2efd4 - If a file is empty, still try to search it. (0.72 similarity)
   Author: Andrew Gallant, 2016-09-25 00:45:06 UTC

Searched 2287 commits via hybrid graph search in 3ms
```

The commit that answers the question is called *Add support for memory maps*. `--grep` never surfaces it — you can only grep for "memory maps" once you already know that's the answer.

Example:

https://github.com/user-attachments/assets/91d33745-24ac-47ef-8a82-7ad6510eb17d


## Why?

Traditional git search is **keyword-based**. You need to guess the exact words the author used:

```bash
git log --grep="race"     # 847 results 😵
git log -S "mutex"        # Maybe? 🤷
```

**git-semantic** understands **meaning**. Search for "race condition" and find commits about "concurrent access" or "synchronization bugs" - even if those exact words aren't in the message.

## Features

- 🔍 **Natural language search** - "fix memory leak" finds more than just those exact words
- 🎯 **Hybrid retrieval** - meaning *and* exact tokens: `CVE-2024-1234`, `src/auth.rs`, a commit hash
- 🧩 **Diverse results** - `--diverse` stops ten near-identical dependency bumps from filling the page
- 🤖 **Scriptable** - `--json` for piping into `jq`, a script, or an LLM
- 🚀 **Fast** - Millisecond searches that stay flat as history grows (HNSW graph index)
- 🔒 **Private** - Everything runs locally with ONNX, no API keys or cloud services
- 🧠 **Your choice of model** - Swap in any ONNX embedding model from Hugging Face, or one on disk
- 📦 **Zero config** - One command. The model downloads and the index builds on first search
- 🎯 **Smart filtering** - By author, date, file, and more
- 🐚 **Shell completions** - bash, zsh, fish, elvish, powershell

## Installation

### Using Cargo (Recommended)

```bash
cargo install git-semantic --locked
```

Alternatively, download the archive for your OS from the [releases page](https://github.com/yanxue06/git-semantic-search/releases) and put its contents on your `PATH`.

The crate is `git-semantic`; the binary it installs is `git-sem`, which git also
runs as a subcommand:

```bash
git sem search "the commit that broke the build"
git-sem search "the commit that broke the build"   # same thing
```

`git sem --help` makes git look for a man page, and there isn't one. Use
`git sem -h` or `git-sem --help`.

The old name, `git-semantic`, still works for now: it prints a one-line note and
hands everything to `git-sem`.

### Shell completions

```bash
git-sem completions zsh  > ~/.zfunc/_git-sem
git-sem completions bash > /etc/bash_completion.d/git-sem
git-sem completions fish > ~/.config/fish/completions/git-sem.fish
```

## Quick Start

```bash
cd /path/to/your/repo
git sem search "your query here"
```

That's it. The first search in a repository downloads the embedding model
(~130MB, once per machine) and indexes the history, saying so as it goes.
Every search after that answers in about 100ms, and says so when there are new
commits to index.

To do that work ahead of time instead — on a new machine, or before a demo:

```bash
git sem init     # download the model
git sem index    # build the index (also picks up new commits incrementally)
```

Any directory inside the repository works, not just the root. Worktrees get
their own index; submodules index into their own git dir.

## Usage

### Basic Search

```bash
git sem search "fix memory leak"
git sem search "add authentication feature"
git sem search "refactor payment logic"
```

### Filters

```bash
# By author
git sem search "refactor" --author=alice

# By date — either bound, or both, inclusive
git sem search "bug fix" --after=2024-01-01
git sem search "bug fix" --after=2024-01-01 --before=2024-06-30

# By file — matches the commit's changed paths
git sem search "optimization" --file=src/auth.rs
git sem search "dependency bump" --file=Cargo.toml
git sem search "refactor" --file=src/index/      # prefix works too

# Manually decide number of matches with the -n flag 
git sem search "feature" -n 5
```

### Semantic, keyword, or both

Embeddings are good at meaning and bad at exact strings — a 384-dimensional
vector cannot reliably tell `CVE-2024-1234` from `CVE-2024-5678`. So search
runs **both** an embedding search and a BM25 keyword search, then fuses the two
rankings. That is the default; you can pin either side:

```bash
git sem search "race condition"      # hybrid (default)
git sem search "CVE-2024-1234"       # hybrid — BM25 nails the exact token
git sem search "auth" --mode semantic  # embeddings only (pre-1.5 behaviour)
git sem search "Cargo.toml" --mode lexical  # keywords only
```

Fusion uses [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
rather than a weighted score blend. Cosine similarity sits in a narrow band
while BM25 is unbounded and corpus-dependent, so any `α` tuned on one repository
is wrong on the next. RRF discards the magnitudes and keeps only the ranks —
nothing to calibrate, nothing to re-tune as the repo grows.

### Diverse results

Relevance ranking has no opinion about redundancy. Ask a busy repo for
"dependency update" and the top ten are ten renovate commits that differ only in
a crate name — technically the ten best answers, practically one answer repeated
ten times.

```bash
git sem search "dependency update" --diverse
git sem search "refactor" --diverse --lambda 0.5   # push harder for novelty
```

`--diverse` reranks with [Maximal Marginal Relevance](https://dl.acm.org/doi/10.1145/290941.291025),
picking each result on relevance *minus* similarity to what is already shown.
`--lambda` balances the two: `1.0` is pure relevance, `0.0` pure novelty,
default `0.7`. The top result never moves.

### Scripting

```bash
git sem search "race condition" --json | jq -r '.results[].hash'
git sem search "auth" --json | jq '.results[] | {subject, files}'
```

Actual output, again from ripgrep's history:

```json
{
  "query": "memory maps",
  "mode": "hybrid",
  "strategy": "approximate",
  "candidates": 2287,
  "diversified": false,
  "took_ms": 1.802042,
  "results": [
    {
      "rank": 1,
      "hash": "5a9883d27c018256c45e450764cf711fe53ce0f3",
      "author": "Andrew Gallant",
      "date": "2016-09-22T00:47:40+00:00",
      "subject": "Try to use memory maps more aggressively on Windows.",
      "message": "Try to use memory maps more aggressively on Windows.\n\nSome brief playing around suggests that it is faster.",
      "similarity": 0.76922643
    }
  ]
}
```

Full 40-character hashes, RFC 3339 dates, and `similarity` omitted entirely on
keyword-only hits — JSON cannot represent NaN, so the field is absent rather
than null. Progress and diagnostics go to stderr, so stdout is always a single
parseable document, even on the run that builds the index.

### Tuning search

Repositories above 2,048 commits are searched through an approximate
nearest-neighbor graph. Two escape hatches let you trade speed for accuracy:

```bash
# Score every commit — exact, and the baseline the graph is measured against
git sem search "race condition" --exact

# Widen the graph's candidate list: slower, higher recall (default 64)
git sem search "race condition" --ef 256
```

Every search prints how it ran, so the tradeoff is never invisible:

```
Searched 48213 commits via graph search in 1ms
```

### Index Management

```bash
# Build, or pick up new commits incrementally
git sem index

# Quick index (messages only, ~5x faster to build)
git sem index --quick

# Full index (messages + diffs, more context) — the default
git sem index --full

# Rebuild from scratch, e.g. to switch modes
git sem index --force

# What's indexed, how big, and which search strategy it will use
git sem stats
```

### Choosing a model

BGE-small is the default because it is small and quick. Any embedding model
with an ONNX export can take its place, from Hugging Face or from disk:

```bash
git sem model BAAI/bge-base-en-v1.5    # a Hugging Face repo
git sem model ./my-model               # a directory: model.onnx + tokenizer.json
git sem model                          # show the active model
git sem model default                  # back to BGE-small
```

Switching downloads the model and embeds a sample sentence before saving the
choice, so a model that can't run is refused up front and the old one stays.

Each index remembers the model that built it. Vectors from two models can't be
compared, so the first search after a switch re-embeds that repository once,
and `git sem stats` says when that is pending. Keyword-only search
(`--mode lexical`) reads no vectors and skips it.

Each of these was switched to, indexed this repository's history, and answered
queries:

| Model | Dimensions | Download | Needs |
|---|---:|---:|---|
| `bge-small-en-v1.5` (default) | 384 | 133 MB | |
| `BAAI/bge-base-en-v1.5` | 768 | 436 MB | |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 90 MB | |
| `Snowflake/snowflake-arctic-embed-s` | 384 | 133 MB | |
| `jinaai/jina-embeddings-v2-small-en` | 512 | 130 MB | |
| `nomic-ai/nomic-embed-text-v1.5` | 768 | 548 MB | prefixes, below |
| `intfloat/e5-small-v2` | 384 | 133 MB | prefixes, below |

How the model pools its token vectors, the prompts it expects on queries and
documents, and its context length are read from the repo's sentence-transformers
files (`1_Pooling/config.json`, `config_sentence_transformers.json`,
`config.json`) when it has them. Flags cover models that don't:

```bash
# nomic and e5 expect prefixes their repos don't declare
git sem model nomic-ai/nomic-embed-text-v1.5 \
  --query-prefix "search_query: " --document-prefix "search_document: "
git sem model intfloat/e5-small-v2 --query-prefix "query: " --document-prefix "passage: "

# this ONNX-only copy of MiniLM ships no pooling settings
git sem model Xenova/all-MiniLM-L6-v2 --pooling mean
```

A model that doesn't say how it pools is refused until `--pooling` is given,
since a wrong guess gives quietly bad results rather than an error.

Supported: BERT-style encoders (BERT, MiniLM, nomic-bert, jina-bert) whose ONNX
graph takes some of `input_ids`, `attention_mask`, and `token_type_ids` and
returns `last_hidden_state` or `sentence_embedding`, with CLS or mean pooling.
Not supported: decoder models that pool the last token, private and gated
repos, and exports that keep their weights in a separate `.onnx_data` file.

## How It Works

1. **Downloads BGE-small-en-v1.5** - A compact AI model (130MB) for semantic embeddings, unless you [chose another](#choosing-a-model)
2. **Indexes your repo** - Converts each commit into a vector (384 dimensions with the default model)
3. **Stores locally** - Binary index saved in `.git/semantic-index` (ignored by git)
4. **Builds a proximity graph** - An HNSW index over those vectors, cached in `.git/semantic-index.hnsw`
5. **Searches by meaning** - Your query becomes a vector; the graph finds its nearest commit vectors without touching most of the repository
6. **ONNX Runtime** - Fast local inference, no cloud services needed

**Stored locations:**
- Model: `~/Library/Application Support/com.git-semantic.git-semantic/models/` (macOS); other Hugging Face models get a folder each inside it
- Model choice: `model.json` beside that folder on macOS, `~/.config/git-semantic/model.json` on Linux (absent means the default)
- Index: `.git/semantic-index` (per repository, inside the git dir, so it is never committed)
- Search graph: `.git/semantic-index.hnsw` (rebuilt automatically when stale)
- Keyword index: `.git/semantic-index.bm25` (same)

## Technical Details

- **Model**: BGE-small-en-v1.5 (BAAI) by default; any BERT-style ONNX encoder via `git sem model`
- **Runtime**: ONNX Runtime for fast local inference
- **Storage**: Bincode serialization (~3KB per Commit)
- **Similarity**: Cosine, computed as a dot product over L2-normalized vectors
- **Retrieval**: hybrid — HNSW vector search fused with BM25 via Reciprocal Rank Fusion
- **Search**: [HNSW](https://arxiv.org/abs/1603.09320) graph traversal above 2,048 commits; exhaustive scan below, where it is genuinely faster
- **Tokenizer**: code-aware — splits paths, `snake_case`, `camelCase`, and letter/digit boundaries, keeping the whole identifier too
- **Diversification**: optional MMR rerank over the retrieved pool
- **Recall**: ≥0.95 recall@10 against exhaustive search, asserted in CI

### Search performance

Top-10 query latency over 384-dimensional embeddings, Apple silicon, `cargo bench`:

| Commits | Exhaustive scan | HNSW graph | Speedup |
|--------:|----------------:|-----------:|--------:|
|   1,000 |          24 µs  |     34 µs  |  0.7x   |
|  10,000 |         235 µs  |     72 µs  |  3.3x   |
|  50,000 |        1180 µs  |     76 µs  | 15.5x   |

Exhaustive scan wins below ~2k commits, which is exactly where the graph is
skipped. Graph latency is near-flat in repository size; the scan is linear.

Building the graph costs ~0.5s per 1k commits, once, and is cached — a rounding
error next to embedding the same commits through ONNX.

### End to end

The table above times retrieval in isolation. What a query actually costs,
measured on a fresh clone of [ripgrep](https://github.com/BurntSushi/ripgrep) at
2,287 commits on an Apple M5 Pro:

| | `--quick` | `--full` |
|---|---|---|
| One-time index build | 16 s | 83 s |
| Index on disk | 4.1 MB | 7.8 MB |
| Graph build | 0.4 s | 0.4 s |

A search is **100 ms wall clock**. The few milliseconds the CLI reports are
embedding the query plus retrieval; the rest is process start and loading the
ONNX model. The microbenchmark above isolates retrieval alone, which is why its
numbers are two orders of magnitude smaller.

## Full-mode output

A full index embeds diffs as well as messages, and results carry a couple of
lines of diff context with them:

```bash
$ git sem search "ONNX integration"

🎯 Most Relevant Commits for: "ONNX integration"

1. 4d8acb9 - docs: Update README with complete ONNX integration details (0.73 similarity)
   Author: yan, 2025-10-13 08:17:23 UTC
   -# git-semantic (IN DEVELOPMENT)
   +# git-semantic

2. 776ff32 - feat: Complete ONNX integration with real BGE embeddings (0.73 similarity)
   Author: yan, 2025-10-13 07:24:37 UTC
   -    let engine = SearchEngine::new(model_manager)?;
   +    let mut engine = SearchEngine::new(model_manager)?;

3. 28e9c31 - Implement ONNX model inference and HuggingFace download (0.69 similarity)
   Author: yan, 2025-10-13 06:50:59 UTC
   +use indicatif::{ProgressBar, ProgressStyle};
   +use ndarray::Array1;
```

## Contributing

Contributions welcome! Please use [Conventional Commits](https://www.conventionalcommits.org/) format:

```bash
feat: add new search feature
fix: resolve memory leak in indexing
docs: update installation instructions
```

## Requirements

- A git repository — any directory inside it, including worktrees and submodules
- ~130MB disk space for the default model (a bigger model takes more)
- Rust 1.88+ (if building from source) — declared as `rust-version`, so cargo checks it for you

## License

MIT

---

**Built with:** Rust 🦀 and ❤️
