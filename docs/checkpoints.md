# Checkpoints and hot loads

## Snapshot layout

Object-storage deployments use this tree. With `rl.cannery: true`, each Cannery volume version is
the snapshot directory itself: its root holds these files and is tagged with that identity.

```text
s3://your-bucket/your-run/
├── STARTUP_SNAPSHOT               # what a new deployment loads first
├── step000001/                    # full anchor
│   ├── snapshot_info.json
│   ├── model-00001-of-000NN.safetensors ...
│   ├── model.safetensors.index.json
│   ├── config.json
│   └── tokenizer files / chat template
└── step000002/                    # delta against step000001
    ├── snapshot_info.json
    └── model-*.safetensors        # compressed deltas, not ordinary weights
```

`snapshot_info.json` for a full anchor:

```json
{"identity": "step000001", "snapshot_type": "full", "policy_version": 1}
```

Serving loads every `*.safetensors` file directly under the anchor and ignores
`model.safetensors.index.json`; your weight spec must load or discard every tensor in them, including a
shard the index omits.

For a delta, name its exact parent and the anchor the chain started from:

```json
{"identity": "step000002", "snapshot_type": "incremental", "policy_version": 2,
 "incremental_snapshot_metadata": {
   "previous_snapshot_identity": "step000001",
   "base_full_snapshot_identity": "step000001",
   "compression_format": "arc_v2", "checksum_format": "alder32"}}
```

`policy_version` is your label and is echoed back in responses. Ancestry comes only from
`previous_snapshot_identity`, never from step numbers.

## Hot-load API

Once a snapshot is completely uploaded, request it (`Authorization: Bearer <your API key>`):

```text
POST https://api.baseten.co/v1/models/MODEL_ID/deployments/DEPLOYMENT_ID/hot_load
{"identity": "step000002", "incremental_snapshot_metadata": {"compression_format": "arc_v2", "checksum_format": "alder32"}}
```

Omit `incremental_snapshot_metadata` for an anchor. With `rl.cannery: true`, every request also sends `source`
(`{"type":"cannery","ref":"bdn:<namespace>/<volume>:<tag>"}`) and its `identity` is one Snapshot name; replicas pull with the
deployment's own Cannery credentials, so `source.token` and `source.api` are rejected. Without `rl.cannery`, `source` is invalid.
Other keys are passed through. `200 {"revision": N}`: the request is stored and every replica will load it (the newest request
wins; `revision` grows with every request). `400`: the body is invalid, and nothing changed. The snapshot itself is checked by each
replica, which reports a bad one in its status. Replicas that missed a request, restart or are added load the newest one.
`GET` the same URL returns the deployment's `revision` and `replicas`, across every cluster the deployment runs in. Each replica
has `replica_id`, `replica_status` (`pending`, `ready`, `not_ready`, `terminating`, `failed` or `unknown`) and a `loading_state`
(null until it reports one) with `current_snapshot_identity`, `target_snapshot_identity`, `revision`, `reason` and a
`hotload_stage`: `loading`, `done`, `rejected` (it kept serving its old snapshot) or `error`. A replica behind the
deployment's `revision` reports `loading`. Poll until every replica is `ready` and `done` at the deployment's `revision`; there
is no deadline. After `rejected` or `error`, read `reason` (a failed Cannery pull starts with `needs hot-load:`) and resend once the
cause is fixed, or request an anchor.
Without `rl.cannery`, `STARTUP_SNAPSHOT` holds a request body, e.g. `{"identity": "step000001"}` (`publish_checkpoint.py startup` writes it). Replicas no request has reached load it, rechecking every 10 s until it names a loadable snapshot.
A replica whose first load fails for any other reason than `needs hot-load:` (the weight spec refuses the
checkpoint's tensors, a download fails, no disk) logs the reason and exits, so the deployment fails visibly
instead of staying unready; on restart it loads the newest saved request, else `STARTUP_SNAPSHOT`.

## Delta format

Delta shards hold `zstd(parent XOR new)` per changed tensor, with the new bytes' Adler-32 in the shard
metadata. The [delta format](delta-format.md) page specifies hops, shard names, entries and checksums.

## Publishing with `publish_checkpoint.py`

[`publish_checkpoint.py`](../publish_checkpoint.py) (`pip install boto3 numpy safetensors zstandard`;
see `--help`) publishes anchors and deltas in this layout, reusing the anchor's shard file names. For
`gs://`, set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` to an HMAC key with `roles/storage.objectUser`.

```sh
python publish_checkpoint.py full --dir HF_DIR --bucket s3://your-bucket/run --identity step000001 --policy-version 1
python publish_checkpoint.py startup --bucket s3://your-bucket/run --identity step000001
```

`delta --parent --new` diffs two exports into a delta, `from-miles-delta` regroups a trainer's own
disk delta ([training loops](training-loops.md)), and `verify --parent HF_DIR --delta DIR` applies a
delta locally and checks every checksum.

## Best practices

- **Request a snapshot only once it is complete:** every shard, then `snapshot_info.json`. Incomplete snapshots fail their checks.
- **Never modify a published snapshot.** Write a new identity instead. Identities must be unique.
- **Diff against exactly what you published:** the parent's on-disk bytes after quantization, not your trainer's master weights.
- **Keep the checkpoint format fixed.** Anchors must be complete and use the deployed layout: 128×128
  block-FP8 for GLM; published MXFP4 for Kimi K3; canonical FP8 32×32/MXFP4
  with BF16 `wo_a`, FP32 dense block scales and MXFP4 +0 zero nibbles for DeepSeek V4.1 Flash; published BF16 (FP32 `A_log`, gated norms) for Qwen 3.5; published BF16, those tensors widened on GPU, for Qwen 3.8. Changing `config.json`, tokenizer or chat template needs a redeploy.
- **The vision encoder is frozen.** A delta that changes vision-encoder tensors is rejected before
  the pause; the old policy keeps serving. A new anchor reloads its own encoder (GLM 5.3 Flash: FP32).
- **Publish a new anchor occasionally,** for example when a chain gets long or a large share of
  weights changed. Deltas prepare while serving and can take a few minutes; an anchor swap takes
  longer, and serving can slow while it prepares.
- **Requesting faster than updates apply is fine:** the newest request wins, and its deltas apply together.
- **Keep the anchor and every later delta;** restarts rebuild from them. Delete only older ones.
- **Track the policy per sample.** Request [`engine_data`](rl-api.md) and record `policy_version` and
  `replica_id` with each rollout. Replicas update independently, so they can briefly differ.
