import { defineConfig } from "@playwright/test";

const microphone = process.env.TUTOR_BROWSER_MIC_WAV;

export default defineConfig({
  testDir: "tests",
  use: {
    baseURL: process.env.TUTOR_BROWSER_URL ?? "http://127.0.0.1:8000",
    channel: process.env.PLAYWRIGHT_CHANNEL || undefined,
    viewport: { width: 1440, height: 900 },
    actionTimeout: 10_000,
    launchOptions: microphone ? { args: [
      "--use-fake-ui-for-media-stream",
      "--use-fake-device-for-media-stream",
      `--use-file-for-fake-audio-capture=${microphone}%noloop`,
    ] } : undefined,
  },
});
