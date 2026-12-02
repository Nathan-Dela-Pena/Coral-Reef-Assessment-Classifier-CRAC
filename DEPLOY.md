# Deploying CRAC to Hugging Face Spaces

The API serves the dashboard itself (`crac/api/main.py` mounts `dashboard/src` at
`/`), so this is one container, not a separate frontend and backend.

Everything in this repo is ready. What follows is the part only you can do, because
it needs your Hugging Face account.

## Which host

**Google Cloud Run** is the working default. Cloud Build compiles the image
remotely, so no local Docker is needed, and 1 GB of RAM leaves PyTorch room to
breathe. See "Cloud Run" below.

**Hugging Face Spaces** needs a payment method on the account. A free HF account
is issued `limit=0` for the `cpu-basic` flavor, so a Docker Space uploads fine and
then sits at PAUSED with:

    Quota exceeded for flavor cpu-basic (requested=1): current=0, limit=0

Nothing in the repo causes this and no amount of recreating the Space clears it.
A static Space still runs on a free account, which is misleading: it reports
RUNNING right up until the upload turns it into a Docker Space. Card on file moves
the limit off zero; the Spaces steps below work unchanged once it does.

**Vercel cannot host the API at all.** Hobby serverless functions cap at 250 MB
unzipped and torch is 567 MB installed. It could serve `dashboard/src` as a static
site pointed at an API hosted elsewhere -- `app.js` reads `location.origin`, so that
is a one-line change.

## Cloud Run

Install the SDK. This is the standalone installer, not Homebrew, which no longer
builds bottles for Intel macOS:

```bash
curl https://sdk.cloud.google.com | bash
exec -l $SHELL
gcloud init
```

Then, from the project root:

```bash
gcloud run deploy crac \
  --source . \
  --region us-central1 \
  --memory 1Gi \
  --cpu 1 \
  --allow-unauthenticated \
  --timeout 120
```

`--source .` ships the build context to Cloud Build and uses the Dockerfile here,
so Docker never has to run on your machine. The first build takes 5 to 10 minutes,
almost all of it installing torch; later ones reuse the cached dependency layer.

`--memory 1Gi` is deliberate. Torch plus ResNet-18 sits around 400 to 600 MB
resident, so the 512 MB default would leave you debugging intermittent OOM kills
rather than looking at reef photos.

Nothing needs to change for the port: Cloud Run injects `PORT` and the Dockerfile
reads it at runtime, defaulting to 7860 when it is absent.

### What ships with it

Unlike the Spaces flow, there is no separate repo to populate: `--source .` uploads
the working tree. What it uploads is decided by `.gcloudignore`, and that file's
existence is load-bearing. Without it gcloud falls back to `.gitignore`, which
excludes exactly the two files the service needs most:

    data/models/<version>/      the trained weights
    data/processed/crac.duckdb  what the /sites endpoints read

A deploy missing them builds and starts cleanly, then reports "No trained model is
loaded" and "no observations ingested" on every card. Healthy-looking and useless,
which is the same failure shape as forgetting step 4 on Spaces.

Confirm both exist locally before deploying:

```bash
ls data/models/resnet18-20261202-0220/weights.pt data/processed/crac.duckdb
```

and confirm the upload actually carried them, by checking the running service
rather than trusting the build log:

```bash
curl -s https://<your-service-url>/health
```

`"model_loaded": true` is the answer you want.

### Cost

A portfolio-traffic service scales to zero between visits and stays inside the
free tier. Set a hard ceiling anyway, so a crawler cannot run up a bill:

```bash
gcloud run services update crac --region us-central1 --max-instances 3
```

## Hugging Face Spaces

Everything below works once the account has a payment method; see "Which host".

### What ships, and what does not

Two files the running app needs are gitignored in this repo, by design -- weights and
a database do not belong in source control:

| path | size | without it |
|---|---|---|
| `data/models/resnet18-20261202-0220/` | 43 MB | `/health` reports `model_loaded: false`, `/classify` returns 503 |
| `data/processed/crac.duckdb` | 2.3 MB | every `/sites` endpoint returns 503 |

They have to be force-added to the Space repo. That is step 4, and it is the step
people forget. The app boots without them and fails honestly rather than crashing,
which means a broken deploy looks like a working one until you click something.

### Steps

### 1. Create the Space

Go to https://huggingface.co/new-space

- **Owner**: your account
- **Space name**: `crac` (the URL becomes `huggingface.co/spaces/<you>/crac`)
- **License**: MIT
- **SDK**: **Docker** -> **Blank**
- **Hardware**: CPU basic (free)
- **Visibility**: Public

### 2. Clone it and add a remote

A Space is a git repo. Clone it next to this one -- do not clone it inside this
checkout.

```bash
cd ~/Coding\ Projects
git clone https://huggingface.co/spaces/<you>/crac crac-space
cd crac-space
```

If it asks for a password, use an access token, not your account password:
https://huggingface.co/settings/tokens -> **New token** -> type **Write**.

### 3. Copy the project in

```bash
cd ~/Coding\ Projects/crac-space

# Source, dashboard, container definition
rsync -a --exclude='.git' \
  ../Coral-Reef-Assessment-Classifier-CRAC-/{crac,dashboard,Dockerfile,.dockerignore,pyproject.toml} .

# The Space's own README carries the YAML frontmatter that configures it.
# This must be the README at the repo root, not the project's.
cp ../Coral-Reef-Assessment-Classifier-CRAC-/deploy/huggingface/README.md README.md
```

### 4. Add the model and the database (the step people miss)

```bash
cd ~/Coding\ Projects/crac-space
SRC=../Coral-Reef-Assessment-Classifier-CRAC-

mkdir -p data/models data/processed data/raw
cp -R $SRC/data/models/resnet18-20261202-0220 data/models/
cp $SRC/data/processed/crac.duckdb data/processed/
cp -R $SRC/data/raw/images data/raw/          # the one-click sample photos

# Weights are binary and 43 MB: track them with git-lfs, not as a blob.
git lfs install
git lfs track "*.pt"
git lfs track "*.duckdb"
git add .gitattributes
```

### 5. Push

```bash
git add -A
git commit -m "Deploy CRAC: dashboard, API and trained model"
git push
```

The build takes roughly 5 to 10 minutes the first time, almost all of it installing
torch. Watch it under the **Logs** tab on the Space page. Later pushes that do not
touch `pyproject.toml` or `crac/` reuse the cached dependency layer and take under a
minute.

### 6. Check it

Open `https://<you>-crac.hf.space/health`. You want:

```json
{"status":"ok","model_loaded":true,"model_version":"resnet18-20261202-0220","model_error":null}
```

If `model_loaded` is `false`, step 4 did not land -- check that
`data/models/resnet18-20261202-0220/weights.pt` is actually in the Space repo and
tracked by LFS (`git lfs ls-files`).

Then open the Space itself and upload a reef photo.

### Things worth knowing

**It sleeps.** A free Space pauses after about 48 hours with no visitors, and the
next visit waits roughly 30 seconds for a cold start. Fine for a portfolio link;
not fine as an API someone else's code depends on.

**The sample images are synthetic.** `data/raw/images` holds the generated demo
textures, and `/samples` reports `"synthetic": true` so the UI can label them. They
prove the upload path works. They are not coral, and nothing about the model's real
accuracy can be read off them. Replacing them with a handful of real reef photos you
have the right to redistribute would make the demo considerably more honest -- check
the BHD Corals licence terms before copying its images anywhere.

**The rate limit is per process.** `/classify` allows 20 requests per 60 seconds per
client (`CRAC_CLASSIFY_RATE`, `CRAC_CLASSIFY_WINDOW`), enforced in memory by
`SlidingWindowLimiter`. One Space is one process, so the limit holds here -- but it is
a brake on casual abuse, not an authorization boundary, as its docstring says.

**CORS is wide open.** `allow_origins=["*"]` at `crac/api/main.py:50` is harmless
while the dashboard is served from the same origin, which on a Space it is. Tighten
it if you ever split the frontend onto Vercel.

**Updating the model later.** Copy the new version folder into `data/models/`,
commit, push. `latest_version()` orders by the `trained_at` in each
`hyperparameters.json`, so the newest export wins regardless of how its name sorts.
Delete the old folder once you are happy with the new one.
