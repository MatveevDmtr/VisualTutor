import { expect, test } from "@playwright/test";

test("a new typed question interrupts voice playback and drops queued fragments", async ({page, request}) => {
  const created = await request.post("/api/sessions", {data:{title:"Voice dialogue verification"}});
  expect(created.status()).toBe(201);
  const {id} = await created.json();
  const endpoint = "/api/sessions/" + id;
  try {
    await page.addInitScript(session => {
      localStorage.setItem("visual-tutor-session", session);
      const sources = new WeakMap<HTMLMediaElement, string>();
      Object.defineProperty(HTMLMediaElement.prototype, "src", {
        get(this: HTMLMediaElement) { return sources.get(this) ?? ""; },
        set(this: HTMLMediaElement, value: string) { sources.set(this, value); },
      });
      HTMLMediaElement.prototype.play = function () {
        if (this.src.startsWith("blob:")) {
          const html = document.documentElement;
          html.dataset.clips = String(Number(html.dataset.clips ?? "0") + 1);
          const element = this;
          Object.assign(window, {finishClip: () => element.dispatchEvent(new Event("ended"))});
        }
        return Promise.resolve();
      };
    }, id);
    const commands: string[] = [];
    let firstTurn: string | undefined;
    await page.routeWebSocket(endpoint + "/live", socket => {
      socket.onMessage(payload => {
        const event = JSON.parse(String(payload));
        commands.push(event.type);
        if (event.type !== "turn") return;
        const turn = event.request_id;
        const sendAudio = (requestId: string) => socket.send(JSON.stringify({
          type:"audio", turn:requestId, wav:"AAAA", cues:[],
        }));
        socket.send(JSON.stringify({type:"user", turn, text:event.text, voice_only:true}));
        if (!firstTurn) {
          firstTurn = turn;
          sendAudio(turn);
          sendAudio(turn);
          sendAudio(turn);
        } else {
          sendAudio(firstTurn);
          sendAudio(turn);
        }
      });
    });
    await page.goto("/");
    await expect(page.getByRole("status")).toHaveText("Готов к уроку");
    const input = page.getByRole("textbox", {name:"Сообщение преподавателю"});
    await input.fill("А зачем нужны веса?");
    await input.press("Enter");
    await expect(page.locator("html")).toHaveAttribute("data-clips", "1");
    await expect(page.locator(".message.assistant")).toHaveCount(0);
    await expect(page.getByText("А зачем нужны веса?", {exact:true})).toBeVisible();
    await page.evaluate("window.finishClip()");
    await expect(page.locator("html")).toHaveAttribute("data-clips", "2");
    await input.fill("А почему их сумма равна единице?");
    const send = page.getByRole("button", {name:"Отправить сообщение"});
    await expect(send).toBeEnabled();
    await send.click();
    await expect(page.getByText("А почему их сумма равна единице?", {exact:true})).toBeVisible();
    await expect(page.locator("html")).toHaveAttribute("data-clips", "3");
    expect(commands).toEqual(["turn", "cancel", "turn"]);
    await page.evaluate("window.finishClip()");
    await expect(page.getByRole("status")).not.toHaveText("Озвучиваю ответ");
    await expect(page.locator("html")).toHaveAttribute("data-clips", "3");
    await expect(page.locator(".message.assistant")).toHaveCount(0);
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(endpoint)).status()).toBe(204);
  }
});
