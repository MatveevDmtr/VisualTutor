import { expect, test } from "@playwright/test";

test("capture microphone PCM, transcribe and play local speech", async ({ page, request }) => {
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
          document.documentElement.dataset.voicePlayback = "started";
        }, { once: true });
        return play.call(this);
      };
    }, id);
    await page.goto("/");
    await expect(page.getByText("Готов к уроку", { exact: true })).toBeVisible();
    await page.getByText("Настройки звука", { exact: true }).click();
    await page.getByRole("combobox", { name: /Голос/ }).selectOption("ru");
    await page.getByRole("button", { name: /Микрофон/ }).click();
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
