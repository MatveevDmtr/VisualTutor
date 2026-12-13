import { expect, test } from "@playwright/test";

test("replay a saved transcript with automatic speech off", async ({page, request}, info) => {
  const created = await request.post("/api/sessions", {data:{title:"Transcript replay"}});
  const {id} = await created.json();
  const endpoint = "/api/sessions/" + id;
  const transcript = "Точка x_t движется вдоль поля $v_{\\theta}$.";
  try {
    await page.addInitScript(session => {
      localStorage.setItem("visual-tutor-session", session);
      localStorage.setItem("visual-tutor-voice", "");
      HTMLMediaElement.prototype.play = function () {
        if (this.src.startsWith("blob:")) {
          const html = document.documentElement;
          html.dataset.clips = String(Number(html.dataset.clips ?? "0") + 1);
        }
        return Promise.resolve();
      };
    }, id);
    await page.route(endpoint, async route => {
      const response = await route.fetch();
      await route.fulfill({response, json:{...await response.json(), messages:[
        {role:"user", content:"Что означают Q и K?"},
        {role:"assistant", transcript:true, content:transcript},
      ]}});
    });
    const commands: Record<string, unknown>[] = [];
    await page.routeWebSocket(endpoint + "/live", socket => {
      socket.onMessage(payload => {
        const event = JSON.parse(String(payload));
        commands.push(event);
        if (event.type === "cancel") {
          socket.send(JSON.stringify({type:"cancelled"}));
        } else if (event.type === "replay") {
          const turn = event.request_id;
          const wav = "UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA==";
          socket.send(JSON.stringify({turn, type:"audio", wav}));
          socket.send(JSON.stringify({turn, type:"done"}));
        }
      });
    });
    await page.goto("/");
    await expect(page.locator(".transcript .katex annotation")).toHaveText(["x_t", "v_{\\theta}"]);
    const replay = page.getByRole("button", {name:"Озвучить", exact:true});
    await replay.click();
    await expect(page.locator("html")).toHaveAttribute("data-clips", "1");
    expect(commands[0]).toMatchObject({type:"replay", message_index:1, content:transcript});
    await page.getByRole("button", {name:"Остановить ответ"}).click();
    await replay.click();
    await expect(page.locator("html")).toHaveAttribute("data-clips", "2");
    await expect(page.locator(".message")).toHaveCount(2);
    expect(commands.map(command => command.type)).toEqual(["replay", "cancel", "replay"]);
    await page.screenshot({path:info.outputPath("transcript-replay.png")});
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(endpoint)).status()).toBe(204);
  }
});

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
