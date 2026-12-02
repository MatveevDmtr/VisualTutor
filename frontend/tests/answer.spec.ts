import { expect, test } from "@playwright/test";

test("format streamed and restored assistant answers with Markdown and math", async ({ page, request }) => {
  const created = await request.post("/api/sessions", { data: { title: "Answer formatting verification" } });
  expect(created.status()).toBe(201);
  const { id } = await created.json();
  const endpoint = "/api/sessions/" + id;
  const question = "**Показать формулу**";
  const chunks = [
    "## Рекуррентный слой\n\n**Скрытое состояние** ",
    "обозначим \\(h_t\\).\n\n\\[\\begin{aligned}h_t &= \\tanh(W h_{t-1})\\end{aligned}\\]\n\n",
    "| Модель | Блок |\n| --- | --- |\n| RNN | Рекуррентный |\n\n",
    "\x60\\(literal\\)\x60\n\n<img src=\"https://example.invalid/tracker.png\">",
  ];
  let messages: { role: string; content: string }[] = [];
  try {
    await page.addInitScript(session => localStorage.setItem("visual-tutor-session", session), id);
    await page.route(endpoint, async route => {
      const snapshot = await route.fetch();
      await route.fulfill({ response: snapshot, json: { ...(await snapshot.json()), messages } });
    });
    await page.routeWebSocket(endpoint + "/live", socket => {
      socket.onMessage(message => {
        const turn = JSON.parse(String(message));
        if (turn.type !== "turn") return;
        socket.send(JSON.stringify({ type: "user", text: turn.text, turn: turn.request_id }));
        for (const text of chunks) {
          socket.send(JSON.stringify({ type: "delta", text, turn: turn.request_id }));
        }
      });
    });
    await page.goto("/");
    await expect(page.getByRole("status")).toHaveText("Готов к уроку");
    const input = page.getByRole("textbox", { name: "Сообщение преподавателю" });
    await input.fill(question);
    await input.press("Enter");

    const answer = page.locator(".message.assistant .answer");
    await expect(answer.getByRole("heading", { name: "Рекуррентный слой" })).toBeVisible();
    await expect(answer.locator("strong")).toHaveText("Скрытое состояние");
    await expect(answer.locator("p > .katex")).toHaveCount(1);
    await expect(answer.locator(".katex-display .katex")).toBeVisible();
    await expect(answer.locator(".katex-error")).toHaveCount(0);
    await expect(answer.getByRole("table").getByText("Рекуррентный", { exact: true })).toBeVisible();
    await expect(answer.locator("code")).toHaveText("\\(literal\\)");
    await expect(answer.locator("img")).toHaveCount(0);
    await expect(page.locator(".message.user p")).toHaveText(question);

    messages = [{ role: "user", content: question }, { role: "assistant", content: chunks.join("") }];
    await page.reload();
    await expect(answer.locator(".katex-display .katex")).toBeVisible();
    await expect(answer.getByRole("table")).toBeVisible();
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(endpoint)).status()).toBe(204);
  }
});
