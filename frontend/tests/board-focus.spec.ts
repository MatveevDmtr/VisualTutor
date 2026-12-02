import { expect, test } from "@playwright/test";

test("point to the current audio segment's board object and clear focus on stop", async ({ page, request }, info) => {
  const created = await request.post("/api/sessions", { data: { title: "Narration focus verification" } });
  expect(created.status()).toBe(201);
  const { id } = await created.json();
  const endpoint = "/api/sessions/" + id;
  try {
    const updated = await request.patch(endpoint + "/board", { data: {
      op: "add",
      elements: [
        { id: "query", kind: "rectangle", label: "Запрос" },
        { id: "value", kind: "circle", label: "Значение", x: 400 },
      ],
    } });
    expect(updated.ok()).toBeTruthy();
    await page.addInitScript(session => {
      localStorage.setItem("visual-tutor-session", session);
      localStorage.setItem("visual-tutor-voice", "ru");
      let allowed = false;
      const sources = new WeakMap<HTMLMediaElement, string>();
      Object.defineProperty(HTMLMediaElement.prototype, "src", {
        get(this: HTMLMediaElement) { return sources.get(this) ?? ""; },
        set(this: HTMLMediaElement, value: string) { sources.set(this, value); },
      });
      Object.defineProperty(HTMLMediaElement.prototype, "currentSrc", {
        get(this: HTMLMediaElement) { return this.src; },
      });
      HTMLMediaElement.prototype.play = function () {
        if (!this.src.endsWith("AAAA") && !this.src.endsWith("BBBB")) return Promise.resolve();
        const element = this;
        document.documentElement.dataset.clip = this.src.slice(-4);
        Object.assign(window, {
          beginClip: () => element.dispatchEvent(new Event("playing")),
          waitClip: () => element.dispatchEvent(new Event("waiting")),
          endClip: () => element.dispatchEvent(new Event("ended")),
          allowClip: () => { allowed = true; },
        });
        return allowed ? Promise.resolve() : Promise.reject(new DOMException("Test policy", "NotAllowedError"));
      };
    }, id);
    await page.routeWebSocket(endpoint + "/live", socket => {
      socket.onMessage(message => {
        const incoming = JSON.parse(String(message));
        if (incoming.type !== "turn") return;
        const turn = incoming.request_id;
        socket.send(JSON.stringify({type: "user", turn, text: incoming.text}));
        socket.send(JSON.stringify({type: "delta", turn, text: "Объяснение."}));
        socket.send(JSON.stringify({type: "audio", turn, clip: "first", wav: "AAAA", focus: "query"}));
        socket.send(JSON.stringify({type: "audio", turn, clip: "second", wav: "BBBB", focus: "value"}));
      });
    });
    await page.goto("/");
    await expect(page.getByRole("status")).toHaveText("Готов к уроку");
    const prompt = page.getByRole("textbox", { name: "Сообщение преподавателю" });
    await prompt.fill("Разбери схему внимания");
    await prompt.press("Enter");
    const blocked = page.getByRole("button", { name: "Воспроизвести звук" });
    const focused = page.locator("[data-narration-focus]");
    await expect(blocked).toBeVisible();
    await expect(focused).toHaveCount(0);
    await page.evaluate("window.allowClip()");
    await blocked.click();
    await expect(focused).toHaveCount(0);
    await page.evaluate("window.beginClip()");
    await expect(focused).toHaveAttribute("data-narration-focus", "query");
    await page.evaluate("window.waitClip()");
    await expect(focused).toHaveCount(0);
    await page.evaluate("window.beginClip()");
    await expect(focused).toHaveAttribute("data-narration-focus", "query");
    await page.evaluate("window.endClip()");
    await expect(page.locator("html")).toHaveAttribute("data-clip", "BBBB");
    await expect(focused).toHaveCount(0);
    await page.evaluate("window.beginClip()");
    await expect(focused).toHaveAttribute("data-narration-focus", "value");
    await page.locator("section[aria-label='Доска']").screenshot({path: info.outputPath("focus.png")});
    await page.getByRole("button", {name: "Остановить ответ"}).click();
    await page.evaluate("window.beginClip()");
    await expect(focused).toHaveCount(0);
    expect((await (await request.get(endpoint)).json()).board.revision).toBe(1);
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(endpoint)).status()).toBe(204);
  }
});
