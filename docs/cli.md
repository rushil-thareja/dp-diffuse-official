# Command line

`pip install -e .` installs the `dp-diffuse` command. Every subcommand takes `--json` for output another program can parse, and `--help` for all options.

## paraphrase

```bash
dp-diffuse paraphrase doc.txt                                  # LLaDA, balanced, spans from the Privacy Filter
dp-diffuse paraphrase doc.txt --model dream --preset strict
dp-diffuse paraphrase doc.txt --beta 0.005 --eta 20            # any setting
dp-diffuse paraphrase doc.txt --spans spans.json               # exactly these spans
dp-diffuse paraphrase doc.txt --spans spans.json --detect      # these and the filter's
dp-diffuse paraphrase doc.txt --stream                         # draw the canvas on stderr while it is written
dp-diffuse paraphrase doc.txt --out result.json                # paraphrase, certificate, spans, trajectory
cat doc.txt | dp-diffuse paraphrase - --json > result.json
```

The paraphrase goes to stdout and everything else to stderr, so `dp-diffuse paraphrase doc.txt > out.txt` keeps only the text.

| Option | Default | |
|---|---|---|
| `--model` | `llada` | `llada`, `dream`, or a name registered in Python |
| `--model-path` | | local checkpoint folder for `--model` |
| `--preset` | `balanced` | see `dp-diffuse presets` |
| `--beta`, `--eta` | | instead of `--preset` |
| `--spans` | | JSON list of `{"start", "end", "label"}` |
| `--detect` | | also run the filter when `--spans` is given |
| `--labels` | all | filter categories to keep, comma-separated |
| `--filter-device` | `cpu` | where the filter runs |
| `--device` | `cuda` | where the model runs |
| `--k` | 2 | positions committed per step |
| `--gen-length` | 896 | canvas length, a multiple of 64 |
| `--kappa` | 10 | weight of public confidence in the selection |
| `--seed` | random | for reproduction only: a known seed voids the guarantee |

## redact

```bash
dp-diffuse redact doc.txt                       # the redacted text; the span count goes to stderr
dp-diffuse redact doc.txt --device cuda --json  # spans as JSON, ready for --spans
dp-diffuse redact doc.txt --spans extra.json    # merged with spans of your own
```

## epsilon and presets

```bash
dp-diffuse epsilon --beta 0.01 --eta 30         # (798.8, 1e-06)-DP for the full trajectory
dp-diffuse epsilon --beta 3 --eta 150 --prop1-only   # as Dream is charged
dp-diffuse presets --model dream --k 4
```

Neither needs a GPU or a model.

## Many documents

`examples/batch_paraphrase.py` reads JSONL (`{"id", "text", "spans"?}` per line) and appends one result per line. It skips ids already in the output, so an interrupted run can be restarted with the same command.
