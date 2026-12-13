import { expect, test } from "@playwright/test";

test("point to the current audio segment's board object and clear focus on stop", async ({ page, request }, info) => {
  const created = await request.post("/api/sessions", { data: { title: "Narration focus verification" } });
  expect(created.status()).toBe(201);
  const { id } = await created.json();
  const endpoint = "/api/sessions/" + id;
  let revealSnapshot!: () => void;
  const snapshotReady = new Promise<void>(resolve => { revealSnapshot = resolve; });
  try {
    const updated = await request.patch(endpoint + "/board", { data: {
      op: "add",
      elements: [
        { id: "query", kind: "rectangle", label: "Запрос" },
        { id: "value", kind: "circle", label: "Значение", x: 400, y: 1850 },
        { id: "signal", kind: "connector", source: "query", target: "value", edge_role: "conditioning", latex: "V" },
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
      let time = 0;
      Object.defineProperty(HTMLMediaElement.prototype, "currentTime", {
        get() { return time; },
      });
      HTMLMediaElement.prototype.play = function () {
        if (!this.src.startsWith("blob:")) return Promise.resolve();
        const element = this;
        Object.assign(window, {
          beginClip: () => element.dispatchEvent(new Event("playing")),
          waitClip: () => element.dispatchEvent(new Event("waiting")),
          positionClip: (seconds: number) => {
            time = seconds;
            element.dispatchEvent(new Event("timeupdate"));
          },
          allowClip: () => { allowed = true; },
        });
        return allowed ? Promise.resolve() : Promise.reject(new DOMException("Test policy", "NotAllowedError"));
      };
    }, id);
    await page.route(endpoint, async route => {
      await snapshotReady;
      await route.continue();
    });
    await page.routeWebSocket(endpoint + "/live", socket => {
      socket.onMessage(message => {
        const incoming = JSON.parse(String(message));
        if (incoming.type !== "turn") return;
        const turn = incoming.request_id;
        socket.send(JSON.stringify({type: "user", turn, text: incoming.text}));
        socket.send(JSON.stringify({type: "delta", turn, text: "Объяснение."}));
        socket.send(JSON.stringify({type: "audio", turn, wav: "AAAA", cues: [
          {start_ms: 0, focus: "query"}, {start_ms: 650, focus: "signal"}, {start_ms: 1000, focus: "value"},
        ]}));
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
    revealSnapshot();
    await page.evaluate("window.allowClip()");
    await blocked.click();
    await expect(focused).toHaveCount(0);
    await page.evaluate("window.beginClip()");
    await expect(focused).toHaveAttribute("data-narration-focus", "query");
    await page.evaluate("window.waitClip()");
    await expect(focused).toHaveCount(0);
    await page.evaluate("window.beginClip()");
    await expect(focused).toHaveAttribute("data-narration-focus", "query");
    await page.evaluate("window.positionClip(0.7)");
    await expect(focused).toHaveAttribute("data-narration-focus", "signal");
    await page.evaluate("window.positionClip(1.1)");
    await expect(focused).toHaveAttribute("data-narration-focus", "value");
    await expect(page.locator('[data-object="value"]')).toBeInViewport();
    await page.locator("section[aria-label='Доска']").screenshot({path: info.outputPath("focus.png")});
    await page.getByRole("button", {name: "Остановить ответ"}).click();
    await page.evaluate("window.beginClip()");
    await page.evaluate("window.positionClip(0)");
    await expect(focused).toHaveCount(0);
    expect((await (await request.get(endpoint)).json()).board.revision).toBe(1);
  } finally {
    revealSnapshot();
    await page.close();
    await expect.poll(async () => (await request.delete(endpoint)).status()).toBe(204);
  }
});
