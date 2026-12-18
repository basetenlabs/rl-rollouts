# Deploy a recipe

We enable BIS, runtime OIDC for BIS and your recipe's accelerator (B200, B300, GB300, H200 or H100) on your
Baseten workspace.
Custom models and SGLang patches must also be [enabled for your organization](../README.md#bring-your-own-model). Then:

1. Install the [Baseten CLI](https://github.com/basetenlabs/baseten-cli#installation) (v1.2.0+) and run `baseten auth login --with-api-key --profile <name>` with your API key on stdin.
2. Let the deployment read your bucket without a stored key: [trust Baseten's OIDC provider](https://docs.baseten.co/organization/oidc#aws)
   in your AWS account and create an IAM role whose trust policy matches your workspace's
   `oidc.baseten.co:sub` (`v=1:org=<org ID>:team=<team ID>:*`) and that may `s3:ListBucket` the bucket and
   `s3:GetObject` your prefix. `baseten org describe` prints your org ID and `baseten org team list` your team
   IDs. The replicas assume the role with a short-lived token Baseten refreshes.
   With `rl.cannery: true` (step 3), skip this step and the first secret below.
3. Create these workspace secrets (Settings → Secrets) with exactly these names:
   - `rl_bdn_partition`: any random string you generate, e.g. `openssl rand -hex 32`.
   - `hf_access_token`, only if the push asks for it: a Hugging Face read token.
4. Pick a recipe folder from the [README](../README.md#use-a-model-we-ship). In its `config.yaml`, set the lines
   marked `EDIT`: `BUCKET` to `s3://bucket/prefix` (ideally near the deployment region), `AWS_ROLE_ARN` to the role
   and `AWS_REGION` to the bucket's region. A recipe with an `rl.cannery` line (also marked `EDIT`) can read
   Snapshots from Cannery volumes instead: set it to `true`; `BUCKET` and its role then go unused. Edit nothing
   else: config changes depart from the documented recipe.

   A `gs://bucket/prefix` is read through GCS's S3-compatible API, which takes only an HMAC key: replace
   `AWS_ROLE_ARN` and `AWS_REGION` with `AWS_SECRET_NAME: rl_checkpoint_reader`, add `rl_checkpoint_reader: null`
   under `secrets`, and create that secret as `{"aws_access_key_id": "...", "aws_secret_access_key": "...",
   "aws_region": "us-east-1"}` from `gcloud storage hmac create SA_EMAIL` for a service account with
   `roles/storage.objectViewer` on the bucket.
5. Publish an anchor and name it in [`STARTUP_SNAPSHOT`](checkpoints.md#hot-load-api), then
   `baseten model push --dir <recipe folder> --override-name <your model name> --profile <name> --wait`.
   With `rl.cannery: true`, push first, then request a full Snapshot with its `source`, unless Baseten mounts one at start.
6. Call `https://model-MODEL_ID.api.baseten.co/deployment/DEPLOYMENT_ID/sync/v1/chat/completions`
   (`Authorization: Api-Key <key>`, model = the config's `served_model_name`); see [RL fields](rl-api.md).

A recipe for your own model deploys the same way, with the package fields described in
[Add your own model](add-your-own-model.md#the-dev-loop).
