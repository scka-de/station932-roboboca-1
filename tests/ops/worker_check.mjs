import assert from "node:assert/strict";
import worker from "../../ops/worker.mjs";

const SECRET = "ghp_SUPER_SECRET_TOKEN_987654321";
const ENV = {
  REPO: "example-org/example-bot",
  WORKFLOW: "bot_runs.yaml",
  GITHUB_TOKEN: SECRET,
};

const origFetch = globalThis.fetch;
const origSetTimeout = globalThis.setTimeout;

try {
  // Avoid waiting 10 real seconds during the offline check.
  globalThis.setTimeout = (fn) => {
    fn();
    return 0;
  };

  // 1. 200 passes on the first try with expected URL, method, headers, and body.
  {
    const calls = [];
    globalThis.fetch = async (url, init) => {
      calls.push({ url, init });
      return { status: 200 };
    };
    await worker.scheduled({}, ENV, {});
    assert.equal(calls.length, 1);
    assert.equal(
      calls[0].url,
      "https://api.github.com/repos/example-org/example-bot/actions/workflows/bot_runs.yaml/dispatches"
    );
    assert.equal(calls[0].init.method, "POST");
    assert.equal(calls[0].init.headers.Authorization, `Bearer ${SECRET}`);
    assert.equal(calls[0].init.headers.Accept, "application/vnd.github+json");
    assert.equal(calls[0].init.headers["User-Agent"], "bot-scheduler");
    assert.equal(calls[0].init.body, JSON.stringify({ ref: "main" }));
  }

  // 2. 204 passes on the first try.
  {
    let count = 0;
    globalThis.fetch = async () => {
      count += 1;
      return { status: 204 };
    };
    await worker.scheduled({}, ENV, {});
    assert.equal(count, 1);
  }

  // 3. 403 then 200 retries once and passes.
  {
    const statuses = [403, 200];
    let count = 0;
    globalThis.fetch = async () => {
      const status = statuses[count];
      count += 1;
      return { status };
    };
    await worker.scheduled({}, ENV, {});
    assert.equal(count, 2);
  }

  // 4. 403 twice throws an error containing the status and never the token.
  {
    let count = 0;
    globalThis.fetch = async () => {
      count += 1;
      return { status: 403 };
    };
    let caught = null;
    try {
      await worker.scheduled({}, ENV, {});
    } catch (err) {
      caught = err;
    }
    assert.ok(caught instanceof Error, "expected an Error on repeated 403");
    assert.equal(count, 2);
    assert.ok(caught.message.includes("403"), `unexpected message: ${caught.message}`);
    assert.ok(!caught.message.includes(SECRET), "token leaked into error message");
  }

  console.log("worker_check OK");
} finally {
  globalThis.fetch = origFetch;
  globalThis.setTimeout = origSetTimeout;
}
