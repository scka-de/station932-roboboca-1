// Cloudflare Worker that dispatches the GitHub Actions bot workflow on a schedule.
// Cron trigger: 7,27,47 * * * *
// Variables: REPO ("owner/repo"), WORKFLOW ("bot_runs.yaml")
// Secret: GITHUB_TOKEN (fine-grained token with Actions read/write on REPO)

const RETRY_DELAY_MS = 10_000;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function dispatchOnce(env) {
  const url = `https://api.github.com/repos/${env.REPO}/actions/workflows/${env.WORKFLOW}/dispatches`;
  return fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.GITHUB_TOKEN}`,
      Accept: "application/vnd.github+json",
      "Content-Type": "application/json",
      "User-Agent": "bot-scheduler",
    },
    body: JSON.stringify({ ref: "main" }),
  });
}

export default {
  async scheduled(_controller, env, _ctx) {
    let lastStatus = "network_error";
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        const resp = await dispatchOnce(env);
        if (resp.status >= 200 && resp.status < 300) {
          return;
        }
        lastStatus = String(resp.status);
      } catch {
        lastStatus = "network_error";
      }
      if (attempt === 0) {
        await sleep(RETRY_DELAY_MS);
      }
    }
    throw new Error(`Workflow dispatch failed with status ${lastStatus}`);
  },
};
