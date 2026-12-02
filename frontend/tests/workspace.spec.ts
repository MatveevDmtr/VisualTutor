import { expect, test } from "@playwright/test";

test("create, edit and restore a real whiteboard", async ({ page, request }) => {
  const created = await request.post("/api/sessions", { data: { title: "Board verification" } });
  expect(created.status()).toBe(201);
  const { id } = await created.json();
  try {
    await page.addInitScript((session) => localStorage.setItem("visual-tutor-session", session), id);
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "Интерактивная доска" })).toBeVisible();
    await expect(page.getByRole("status")).toHaveText("Готов к уроку");
    await page.getByRole("button", { name: "Добавить синусоиду" }).click();
    await expect(page.getByRole("slider", { name: "Амплитуда" })).toBeVisible();
    await page.getByRole("slider", { name: "Амплитуда" }).fill("2.4");
    await expect(page.getByText("2.4", { exact: true })).toBeVisible();
    await page.reload();
    await expect(page.getByText("2.4", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Материалы" }).click();
    await page.getByLabel("Загрузить материал").setInputFiles({
      name: "topic.txt", mimeType: "text/plain", buffer: Buffer.from("Attention uses queries, keys and values."),
    });
    await expect(page.getByText("topic.txt", { exact: true })).toBeVisible({ timeout: 20_000 });
    await page.getByRole("button", { name: "Удалить topic.txt" }).click();
    await expect(page.getByText("topic.txt", { exact: true })).toHaveCount(0);
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(`/api/sessions/${id}`)).status()).toBe(204);
  }
});
