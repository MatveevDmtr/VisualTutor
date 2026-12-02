import { expect, test } from "@playwright/test";

test("show a new board at the top and reopen an archived page", async ({page, request}) => {
  const created = await request.post("/api/sessions", {data:{title:"Board pages verification"}});
  expect(created.status()).toBe(201);
  const {id} = await created.json();
  const endpoint = "/api/sessions/" + id;
  try {
    expect((await request.patch(endpoint + "/board", {data:{op:"add", elements:[
      {id:"previous", kind:"rectangle", label:"Предыдущая схема", y:2200},
    ]}})).ok()).toBeTruthy();
    await page.addInitScript(session => localStorage.setItem("visual-tutor-session", session), id);
    await page.routeWebSocket(endpoint + "/live", socket => {
      socket.onMessage(async message => {
        const {type, request_id: turn} = JSON.parse(String(message));
        if (type !== "turn") return;
        const response = await request.patch(endpoint + "/board", {data:{op:"new", elements:[
          {id:"next", kind:"rectangle", label:"Новая схема", y:50},
        ]}});
        expect(response.ok()).toBeTruthy();
        socket.send(JSON.stringify({type:"board", turn, board:await response.json()}));
        socket.send(JSON.stringify({type:"done", turn}));
      });
    });
    await page.goto("/");
    await expect(page.getByRole("status")).toHaveText("Готов к уроку");
    const viewport = page.locator(".board-scroll");
    await expect(page.locator('[data-object="previous"]')).toHaveCount(1);
    await viewport.evaluate(el => {el.scrollTop = el.scrollHeight;});
    expect(await viewport.evaluate(el => el.scrollTop)).toBeGreaterThan(0);
    const prompt = page.getByRole("textbox", {name:"Сообщение преподавателю"});
    await prompt.fill("Новая схема");
    await prompt.press("Enter");
    await expect(page.getByText("Доска 2 из 2")).toBeVisible();
    await expect(page.getByText("Новая схема", {exact:true})).toBeInViewport();
    expect(await viewport.evaluate(el => el.scrollTop)).toBe(0);
    await page.getByRole("button", {name:"Предыдущая доска"}).click();
    await expect(page.getByText("Доска 1 из 2")).toBeVisible();
    await expect(page.locator('[data-object="previous"]')).toHaveCount(1);
    await expect(page.getByRole("button", {name:"Очистить доску"})).toBeDisabled();
    await page.reload();
    await expect(page.getByText("Доска 2 из 2")).toBeVisible();
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(endpoint)).status()).toBe(204);
  }
});
