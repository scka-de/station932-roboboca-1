# Unattended Runs Setup (Testing Area)

Follow these steps in order before turning on scheduled runs.

## 1. Verify no billing account on Google AI Studio

Open Google Cloud / Google AI Studio for the project that owns `GEMINI_API_KEY` and confirm **no billing account is linked**. Google calls do not report per-request cost in their API response, so the money alarm cannot detect charges on that key.

## 2. Create the private log repository

1. Create a **private** GitHub repository to store `forecast_log/`, `reports/`, `started_at.txt`, optional `known_questions.txt`, and any `STOPPED` file.
2. Add an initial commit (for example a `README.md`) so the repository has a default branch.
3. Double-check in repository settings that visibility is **Private**.
4. Generate an SSH deploy key pair and add the public key under **Settings -> Deploy keys** of the private repository with **Allow write access** enabled. Keep the private key for step 3.

## 3. Create the GitHub environment `bot`

In the public bot fork:

1. Open **Settings -> Environments** and create an environment named **`bot`**.
2. Under **Deployment branches and tags**, restrict deployments to **`main`** only.
3. Add these **environment secrets** inside `bot`:
   - `METACULUS_TOKEN`
   - `GEMINI_API_KEY`
   - `OPENROUTER_API_KEY`
   - `HEARTBEAT_CYCLE_SECRET` (from step 5)
   - `HEARTBEAT_COVERAGE_SECRET` (from step 5)
   - `LOG_REPO` (`<owner>/<private-log-repo>`)
   - `LOG_REPO_KEY` (the private SSH deploy key from step 2)
4. Open **Settings -> Secrets and variables -> Actions -> Secrets** and verify that the list of **repository** secrets is **empty**. Because secrets exist only in the `bot` environment, template workflows cannot read them even if enabled by mistake.

## 4. Prepare branches and disable template workflows

1. Create or update the branch **`live`** pointing at the tested commit you want to run.
2. Place `.github/workflows/bot_runs.yaml` on **`main`**, identical to the copy on `live`.
3. Open the **Actions** tab and verify that every upstream template workflow (especially `run_bot_on_tournament.yaml`) is **disabled**.

## 5. Create two Better Stack heartbeats

In Better Stack, create two separate heartbeats:

1. **`cycle`** — expected every **30 minutes**, grace period **90 minutes** (alert after 120 minutes without a signal).
2. **`coverage`** — expected every **30 minutes**, grace period **90 minutes** (alert after 120 minutes without a signal).

Copy each heartbeat URL into the `HEARTBEAT_CYCLE_SECRET` and `HEARTBEAT_COVERAGE_SECRET` environment secrets from step 3.

## 6. Create a GitHub dispatch token for Cloudflare

Create a fine-grained personal access token scoped to **only this bot repository**:

- Permission: **Actions: Read and write**
- Expiration: set an explicit end date (and add a calendar reminder to rotate it).

> Note (not verified): check the exact GitHub permission label when creating the token, and whether a token with Actions read/write can also enable disabled workflows. Keeping all runtime secrets inside the `bot` environment (step 3) protects against that risk.

## 7. Enable runs, test manually, then deploy the Cloudflare Worker

1. In the public bot fork, open **Settings -> Secrets and variables -> Actions -> Variables** and create the repository variable `BOT_ENABLED` = `true`.
2. Open **Actions -> Bot Runs** and click **Run workflow** on `main`. Confirm the public log prints one summary line (`bot: ... | log: saved | coverage: ... | signals: ...`) and that a report appears in the private log repository.
3. Deploy `ops/worker.mjs` as a Cloudflare Worker:
   - Plaintext variables: `REPO` (`<owner>/<bot-fork>`), `WORKFLOW` (`bot_runs.yaml`)
   - Encrypted secret: `GITHUB_TOKEN` (from step 6)
   - Cron Trigger: `7,27,47 * * * *`

## 8. Wait for green signals, then test the alert

1. Wait until **both** Better Stack heartbeats (`cycle` and `coverage`) show green.
2. Set the repository variable `BOT_ENABLED` to `false`.
3. Wait up to **3 hours** for both alert emails (expected 120 minutes after the last green signal).
4. Once both emails have arrived, set `BOT_ENABLED` back to `true`.

## 9. Responding to an alert email

- **`cycle` email:** Open the latest **Bot Runs** workflow run on GitHub Actions and read its single public status line (`bot`, `log`, `coverage`, `signals`) to see whether the bot failed/timed out, git save failed (`access`, `commit`, `rebase`, `push`), or the scheduler stopped triggering runs.
- **`coverage` email:** Open the newest report under `reports/YYYY-MM-DD/` in the private log repository and check the `--- COVERAGE ---` section (`waiting`, `missed`, `unreadable`). Then decide whether to wait for the next cycle, repair a bug/provider issue, or accept the question in `known_questions.txt`.

## 10. Day-to-day operations

- **Switch off:** Set repository variable `BOT_ENABLED` to `false`.
- **Deploy new bot code:** Advance the `live` branch to the reviewed commit and push `live`. (Only update `main` if `.github/workflows/bot_runs.yaml` itself changed.)
- **Accept a known question:** Add its integer question id on its own line in `known_questions.txt` in the private log repository (anything after `#` is ignored) and commit/push.
- **Restart after a money alarm (`STOPPED`):** Read `STOPPED` and the matching report/events in the private log repository to see which model reported a charge, confirm billing and model config are safe, then delete `STOPPED` from the private log repository and push.
