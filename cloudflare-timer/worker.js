// Bot Arena on-time starter (optional). GitHub's own timer runs hours late, so this free Cloudflare
// timer starts the hourly check on time; tick.py then decides what is due.
// The GitHub token it uses should have Actions: write on bot-arena and nothing else.
const REPO = "ninjasam111411/bot-arena";
export default {
  async scheduled(event, env, ctx) {
    ctx.waitUntil(fetch(`https://api.github.com/repos/${REPO}/actions/workflows/tick.yml/dispatches`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_TOKEN}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "bot-arena-timer",
      },
      body: JSON.stringify({ ref: "main" }),
    }));
  },
};
