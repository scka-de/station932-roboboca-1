# Unattended Runs Setup

Follow these steps in order before turning on scheduled runs, and read sections 11–12 before switching from the testing area to a live season or MiniBench.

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
   - `OPENROUTER_PERSONAL_API_KEY` (only for a paid profile: a second OpenRouter key with a credit limit that never resets)
   - `TAVILY_API_KEY`
   - `FRED_API_KEY`
   - `HEARTBEAT_CYCLE_SECRET` (from step 5)
   - `HEARTBEAT_COVERAGE_SECRET` (from step 5)
   - `LOG_REPO` (`<owner>/<private-log-repo>`)
   - `LOG_REPO_KEY` (the private SSH deploy key from step 2)
4. Open **Settings -> Secrets and variables -> Actions -> Secrets** and verify that the list of **repository** secrets is **empty**. Because secrets exist only in the `bot` environment, template workflows cannot read them even if enabled by mistake.
5. Keep the log repository **private**, including after the season ends: with the tool-using agent enabled, it stores archived web pages, search snippets, and FRED figures.

## 4. Prepare branches and disable template workflows

1. Create or update the branch **`live`** pointing at the tested commit you want to run.
2. Place `.github/workflows/bot_runs.yaml` on **`main`**, identical to the copy on `live`.
3. Open the **Actions** tab and verify that every upstream template workflow (especially `run_bot_on_tournament.yaml`) is **disabled**.

## 5. Create two Better Stack heartbeats

In Better Stack, create two separate heartbeats:

1. **`cycle`** — expected every **30 minutes**, grace period **60 minutes** (alert after **90 minutes** without a signal).
2. **`coverage`** — expected every **30 minutes**, grace period **60 minutes** (alert after **90 minutes** without a signal).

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
3. Wait up to **2 hours** for both alert emails (expected 90 minutes after the last green signal).
4. Once both emails have arrived, set `BOT_ENABLED` back to `true`.

## 9. Responding to an alert email

- **`cycle` email (90 minutes without a green `cycle` signal):** Open the latest **Bot Runs** workflow run on GitHub Actions and read its single public status line (`bot`, `log`, `coverage`, `signals`) to see whether the bot failed/timed out, git save failed (`access`, `commit`, `rebase`, `push`), `bot_target.toml` was invalid, or the scheduler stopped triggering runs.
- **`coverage` email (either 90 minutes silent or immediate `/fail`):** Open the newest report under `reports/YYYY-MM-DD/` in the private log repository and read `--- TARGET ---`, `--- URGENT ---`, and `--- COVERAGE ---`:
  - **Closing soon / missed / waiting:** an open question is closing in under 75 minutes without a forecast, or recently closed unanswered.
  - **Ended or unknown tournament:** remove an ended season from `bot_target.toml` the same day so the open incident clears and does not mask later alerts.
  - **Refused comment:** check `forecast_log/comments_refused/` to see why Metaculus rejected the rationale comment.
  - **Withheld too often / withheld limit reached:** three or more forecasts were withheld in 24 hours, or a forecast far from a market price was sent because that limit was reached. Check the report and `events.jsonl` to see whether a defect is causing false mismatches.
  - **Rehearsal given up after 3 tries:** a repeated testing-area question failed three times in the current rehearsal round. This is usually a model outage; inspect that question's errors in the report.
  - **Money alarm:** read `STOPPED` and the report before resuming.
- **What you may and may not do while questions are open:**
  - **Allowed:** restart the bot, rotate or fix an API key, clear `STOPPED` after verifying billing, fix `bot_target.toml`, accept a known question in `known_questions.txt`, repair a defect, or switch the bot off.
  - **Not allowed:** preview forecasts on open or upcoming tournament questions and change the bot's prompts, logic, or parameters in response to them; change the 20-point threshold or the low-confidence option because of what was withheld; release a withheld forecast; or enter one by hand. If the withholding rule looks too strict, review it only after those questions close.

## 10. Day-to-day operations

- **Switch off:** Set repository variable `BOT_ENABLED` to `false`.
- **Order of a deployment that adds secrets or workflow edits:**
  1. Add any new secrets to the GitHub environment `bot` (step 3).
  2. Put the updated `.github/workflows/bot_runs.yaml` on `main` (the older code ignores extra environment variables).
  3. Advance and push the `live` branch to the reviewed commit.
  4. Click **Run workflow** once on `main` and check the single public status line.
  - **Way back:** point `live` back to the previous commit and push; extra environment variables in the workflow do no harm.
- **Deploy new bot code (no workflow/secret changes):** Advance the `live` branch to the reviewed commit and push `live`.
- **Rehearsal rounds (testing area on GitHub Actions only):**
  - When `bot_target.toml` lists only `bot-testing-area`, the bot automatically repeats answered testing-area questions whose newest Metaculus forecast is at least 12 hours old. A new round starts whenever the bot version (`variant`, `config_hash`, `source_hash`) changes, 1 day after the first round of a version started, and 3 days after the start of every later round. New unanswered questions still go first, and each repeated question gets at most 3 tries (the third waits 12 hours).
  - Read the `REHEARSAL` block printed after the summary in the private report:
    - `late` (not sent or withheld within 3 hours of the first try): limit **1**
    - `first try failed` (first try ended without sent, withheld, or postponed): limit **3**
    - `nothing read` (sent without reading any source): limit **1**
    - `cut short` (stopped early by time, model timeout, or the question's money cap): informational, no limit
    - `with a price`: how many questions had a usable market price (`0` means withholding was not exercised)
  - A version passes rehearsal only after **two rounds marked `PASSED` on different days** (with no hidden failed runs in GitHub Actions, no money alarm, and no refused comments). **`PASSED` allows only continuing to run in the testing area**; it does not prove seasonal coverage or forecast quality, and Gemma results do not carry over to another model.
  - Do **not** run `python -m evaluation score` to compare versions on repeated testing-area questions: official scores are attached per question rather than per version, and versions forecast on different days.
- **Paid model (`[spending]` in `bot_profiles.toml`):**
  - Before each paid call the bot checks its caps per question, run and UTC day, and what is left on the key. The `SPENDING` line at the end of the private report shows the use.
  - A paid version repeats no more questions after two passed rounds with at least 5 questions each, or after three rounds. New questions are still answered.
  - `spending stopped` and `paid model refused` in the report fail the `coverage` signal, but do not write `STOPPED`: the bot tries again in the next cycle. Check the key and its balance at OpenRouter, or wait for the next UTC day if the cap `day` was reached.
  - A question that reached its own money cap twice waits until 24 hours have passed since the older stop.
- **Accept a known question:** Add its integer question id on its own line in `known_questions.txt` in the private log repository (anything after `#` is ignored) and commit/push.
- **Restart after a money alarm (`STOPPED`):** Read `STOPPED` and the matching report/events in the private log repository to see which model reported a charge, confirm billing and model config are safe, then delete `STOPPED` from the private log repository and push.

## 11. Switching to a live tournament season

Only the owner makes this edit. Before changing `bot_target.toml`:

1. Confirm which profile competes (it must be `default_profile` in `bot_profiles.toml`), what happens when only free models are available or confidence is low, and that permission to publish in the season is recorded.
2. Confirm `METACULUS_TOKEN` in the `bot` environment belongs to the **first bot** (the one eligible for prizes).

Then:

1. Copy the tournament slug from the Metaculus tournament page URL (for example `spring-futureeval-2027`).
2. Edit `tournaments` in `bot_target.toml` (keep `minibench_allowed = false` unless you are also intentionally enabling MiniBench — see section 12).
3. If the tournament has already been open for more than one hour, delete `started_at.txt` in the private log repository first so older questions are not flagged as missed.
4. Commit the change, advance and push the `live` branch, and click **Run workflow** on GitHub Actions (**never** run `--mode tournament` with a season on the laptop).
5. Read the new report in the private log repository and verify both signals turn green.

## 12. Enabling MiniBench (separate decision)

Only the first MiniBench entry counts for the credit bonus, so this decision is separate from the seasonal tournament and cannot be undone. Before enabling it:

1. Confirm the exact same commit, version, and model that will compete have already passed **two rehearsal rounds on different days** in the testing area, with no later change in `run_bot.py`, `ops/`, `forecast_log/`, or the locked libraries without a new round.
2. Open the MiniBench page on Metaculus and confirm **no round is currently open**.

Then:

1. Add `"minibench"` to `tournaments` and set `minibench_allowed = true` in `bot_target.toml`.
2. Commit, advance `live`, and trigger one run on GitHub Actions.
3. Read the new report in the private log repository and confirm `--- TARGET ---` shows the note `between rounds` for `minibench`.
