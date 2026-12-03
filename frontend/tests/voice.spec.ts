import { expect, test } from "@playwright/test";

test("start the microphone with Alt+M and play a response with the default voice", async ({ page, request }) => {
  test.skip(!process.env.TUTOR_BROWSER_MIC_WAV, "Requires a 16 kHz mono PCM test recording");
  test.setTimeout(60_000);
  const created = await request.post("/api/sessions", { data: { title: "Browser voice verification" } });
  expect(created.status()).toBe(201);
  const { id } = await created.json();
  try {
    await page.addInitScript((session) => {
      localStorage.setItem("visual-tutor-session", session);
      // Observe actual playback on the dynamically created media element.
      const play = HTMLMediaElement.prototype.play;
      HTMLMediaElement.prototype.play = function () {
        this.addEventListener("playing", () => {
          if (this.currentSrc.startsWith("blob:")) document.documentElement.dataset.voicePlayback = "started";
        }, { once: true });
        return play.call(this);
      };
    }, id);
    await page.goto("/");
    await expect(page.getByText("Готов к уроку", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: /Микрофон/ })).toBeEnabled();
    await page.keyboard.press("Alt+m");
    await expect(page.getByRole("button", { name: /Завершить запись/ })).toBeVisible();
    await expect(page.getByText(/сколько будет (два|2) плюс (два|2)/i).first()).toBeVisible({ timeout: 25_000 });
    await expect(page.locator("html")).toHaveAttribute("data-voice-playback", "started", { timeout: 30_000 });
    await page.getByRole("button", { name: "Остановить ответ" }).click();
    await expect(page.getByText("Готов к уроку", { exact: true })).toBeVisible();
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(`/api/sessions/${id}`)).status()).toBe(204);
  }
});

test("draw attention and retain the spoken answer when autoplay needs permission", async ({ page, request }) => {
  test.skip(!process.env.TUTOR_BROWSER_LIVE && !process.env.TUTOR_BROWSER_MIC_WAV, "Requires the live speech-enabled deployment");
  test.setTimeout(210_000);
  const created = await request.post("/api/sessions", { data: { title: "Attention playback verification" } });
  expect(created.status()).toBe(201);
  const { id } = await created.json();
  try {
    await page.addInitScript((session) => {
      localStorage.setItem("visual-tutor-session", session);
      const play = HTMLMediaElement.prototype.play;
      let blocked = false;
      HTMLMediaElement.prototype.play = function () {
        if (!blocked && this.src.startsWith("blob:")) {
          blocked = true;
          return Promise.reject(new DOMException("Test autoplay policy", "NotAllowedError"));
        }
        if (this.src.startsWith("blob:")) {
          this.playbackRate = 3;
          this.addEventListener("ended", () => {
            if (this.currentTime >= this.duration - 0.05) document.documentElement.dataset.voicePlayback = "finished";
          }, {once:true, capture:true});
        }
        return play.call(this);
      };
    }, id);
    await page.goto("/");
    await expect(page.getByText("Готов к уроку", { exact: true })).toBeVisible();
    const prompt = page.getByRole("textbox", { name: "Сообщение преподавателю" });
    await prompt.fill("Нарисуй мне схему механизма внимания");
    await prompt.press("Enter");
    const play = page.getByRole("button", { name: "Воспроизвести звук" });
    await expect(play).toBeVisible({ timeout: 135_000 });
    await expect(page.getByRole("img", { name: "Объекты учебной доски" })).toBeVisible({ timeout: 20_000 });
    expect(await page.locator("[data-object]").count()).toBeGreaterThan(4);
    const stored = await request.get(`/api/sessions/${id}`);
    expect((await stored.json()).board.revision).toBeGreaterThan(0);
    const focus = page.locator("[data-narration-focus]");
    await expect(focus).toHaveCount(0);
    await play.click();
    await expect(play).toHaveCount(0);
    await expect(focus).toHaveCount(1, { timeout: 30_000 });
    await expect(page.locator("html")).toHaveAttribute("data-voice-playback", "finished", {timeout:60_000});
    await expect(focus).toHaveCount(0);
    await expect(page.getByText("Готов к уроку", { exact: true })).toBeVisible();
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(`/api/sessions/${id}`)).status()).toBe(204);
  }
});
