import { expect, test } from "@playwright/test";

test("save selected languages and show a transcript with numbered notes and timed focus", async ({page, request}, info) => {
  const lesson = await request.post("/api/sessions", {data:{title:"Board transcript verification"}});
  expect(lesson.status()).toBe(201);
  const {id} = await lesson.json();
  const path = "/api/sessions/" + id;
  const transcript = "В первом пункте сравниваем x_t с \\(x_{t-1}\\).\n\nЗатем смотрим на блок нормировки.";
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  try {
    const result = await request.patch(path + "/board", {data:{op:"add", elements:[
      {id:"heading", kind:"lesson_title", label:"Порядок вычислений", x:48, y:28, width:858, height:58},
      {id:"operation", kind:"rectangle", label:"Нормировка", x:48, y:120, width:182, height:80},
      {id:"note", kind:"lesson_point", number:1,
        label:"Распределение q(x_{t-1} | x_t, x_0) и модель p_\\theta(x). Оценка \\[\\hat{x}_0\\]. "
          + "Механика внимания: масштабированное произведение и нормализация по строкам",
        latex:"A=\\operatorname{softmax}\\left(\\dfrac{QK^{\\mathsf T}}{\\sqrt{d_k}}\\right)",
        x:48, y:244, width:420, height:109},
      {id:"neighbor", kind:"lesson_point", number:2, label:"Взвешенная сумма", latex:"Y=AV",
        x:486, y:244, width:420, height:109},
      {id:"after", kind:"lesson_point", number:3, label:"Обновлённые токены", x:48, y:370, width:420, height:90},
    ]}});
    expect(result.ok()).toBeTruthy();
    const board = await result.json();
    await page.addInitScript(session => {
      localStorage.setItem("visual-tutor-session", session);
      const sources = new WeakMap<HTMLMediaElement, string>();
      Object.defineProperty(HTMLMediaElement.prototype, "src", {
        get(this: HTMLMediaElement) { return sources.get(this) ?? ""; },
        set(this: HTMLMediaElement, value: string) { sources.set(this, value); },
      });
      let seconds = 0;
      Object.defineProperty(HTMLMediaElement.prototype, "currentTime", {get:() => seconds});
      HTMLMediaElement.prototype.play = function () {
        if (this.src.startsWith("blob:")) {
          const clip = this;
          Object.assign(window, {setClipTime: (time: number) => {
            seconds = time;
            clip.dispatchEvent(new Event("playing"));
            clip.dispatchEvent(new Event("timeupdate"));
          }});
        }
        return Promise.resolve();
      };
    }, id);
    let selected: string[] = [];
    await page.routeWebSocket(path + "/live", socket => {
      socket.onMessage(data => {
        const message = JSON.parse(String(data));
        if (message.type !== "turn") return;
        selected = message.languages;
        const turn = message.request_id;
        for (const event of [
          {type:"user", text:message.text, transcript:true},
          {type:"board", board},
          {type:"delta", text:transcript},
          {type:"audio", wav:"AAAA", cues:[{start_ms:300,focus:"note"}, {start_ms:2000,focus:"operation"}]},
        ]) socket.send(JSON.stringify({...event, turn}));
      });
    });
    await page.goto("/");
    await page.getByText("Языки и звук", {exact:true}).click();
    await expect(page.getByRole("checkbox", {name:"Русский"})).toBeChecked();
    await page.getByRole("checkbox", {name:"English"}).uncheck();
    await expect(page.getByRole("checkbox", {name:"Русский"})).toBeDisabled();
    await page.reload();
    await page.getByText("Языки и звук", {exact:true}).click();
    await expect(page.getByRole("checkbox", {name:"English"})).not.toBeChecked();
    await page.getByRole("checkbox", {name:"English"}).check();
    await page.getByText("Языки и звук", {exact:true}).click();
    await expect(page.getByRole("status")).toHaveText("Готов к уроку");
    await expect(page).toHaveTitle("Visual Tutor — учебная студия");
    const input = page.getByRole("textbox", {name:"Сообщение преподавателю"});
    await input.fill("Объясни attention");
    await input.press("Enter");
    const message = page.locator(".message .transcript");
    await expect(message.locator(".katex annotation")).toHaveText(["x_t", "x_{t-1}"]);
    await expect(message.getByText("Затем смотрим на блок нормировки.", {exact:true})).toBeVisible();
    expect(selected).toEqual(["ru", "en"]);
    const note = page.locator('[data-object="note"]');
    await expect(note.locator(".lesson-point-number")).toHaveText("1");
    await expect(note.locator(".katex")).toHaveCount(4);
    await expect(note.locator(".katex-error")).toHaveCount(0);
    await expect(note.locator(".lesson-point-content")).toContainText("Распределение");
    await expect(note.locator(".lesson-point-content")).toContainText("и модель");
    const bounds = () => page.evaluate(() => {
      const box = (selector: string) => document.querySelector(selector)!.getBoundingClientRect();
      const card = box('[data-object="note"] .lesson-board-point');
      const formula = box('[data-object="note"] .lesson-point-content > .board-formula');
      const neighbor = box('[data-object="neighbor"] .lesson-board-point');
      const next = box('[data-object="after"] .lesson-board-point');
      return formula.bottom <= card.bottom - 4 && Math.abs(card.bottom - neighbor.bottom) < 1
        && next.top >= card.bottom + 4;
    });
    await expect.poll(bounds).toBe(true);
    await expect(note.locator("foreignObject")).not.toHaveAttribute("height", "109");
    await expect(page.locator('[data-object="operation"] .lesson-point-number')).toHaveCount(0);
    const focus = page.locator("[data-narration-focus]");
    await page.evaluate("window.setClipTime(0.4)");
    await expect(focus).toHaveAttribute("data-narration-focus", "note");
    await page.screenshot({path:info.outputPath("lesson-desktop.png")});
    await page.evaluate("window.setClipTime(2.1)");
    await expect(focus).toHaveAttribute("data-narration-focus", "operation");
    await page.getByRole("button", {name:"Остановить ответ"}).click();
    await expect(focus).toHaveCount(0);
    await page.setViewportSize({width:400, height:850});
    await expect.poll(bounds).toBe(true);
    const scrollable = page.locator(".board-scroll");
    await expect.poll(() => scrollable.evaluate(el => el.scrollWidth > el.clientWidth)).toBe(true);
    await page.getByText("Языки и звук", {exact:true}).click();
    await expect(page.getByRole("group", {name:"Языки общения"})).toBeVisible();
    await page.screenshot({path:info.outputPath("lesson-mobile.png"), fullPage:true});
    expect(errors).toEqual([]);
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(path)).status()).toBe(204);
  }
});
