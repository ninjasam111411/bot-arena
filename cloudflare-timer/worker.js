// Bot Arena on-time starter.
// GitHub's own timer can run hours late on small repos, so this free Cloudflare
// timer presses "Run workflow" at the right minute. It can ONLY start these
// workflows: the GitHub token it uses should have Actions: write on bot-arena and nothing else.
const REPO = "ninjasam111411/bot-arena";
const JOBS = {
  "27 12 * * 1-5": ["morning.yml"],            // 7:27am ET plans
  "41 15,17,19 * * 1-5": ["watch.yml"],        // crash watch during market hours
  "43 19 * * 1-5": ["forecast.yml"],           // AI forecasts before the daily run
  "7 20 * * *": ["daily.yml"],                 // 3:07pm ET daily trading run
};
export default {
  async scheduled(event, env, ctx) {
    for (const wf of JOBS[event.cron] || []) {
      ctx.waitUntil(fetch(`https://api.github.com/repos/${REPO}/actions/workflows/${wf}/dispatches`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.GITHUB_TOKEN}`,
          Accept: "application/vnd.github+json",
          "User-Agent": "bot-arena-timer",
        },
        body: JSON.stringify({ ref: "main" }),
      }));
    }
  },
};
