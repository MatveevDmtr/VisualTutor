import { expect, test } from "@playwright/test";

test("render a technical figure with distinct paths and formulas throughout", async ({page, request}, info) => {
  const lesson = await request.post("/api/sessions", {data:{title:"Diagram layout verification"}});
  expect(lesson.status()).toBe(201);
  const {id} = await lesson.json();
  const endpoint = "/api/sessions/" + id;
  try {
    const board = await request.patch(endpoint + "/board", {data:{op:"add", elements:[
      {id:"stage", kind:"group", label:"Проекции", latex:"Q,K,V", x:20, y:35, width:810, height:445,
        members:["input","q","k","v","scores"]},
      {id:"input", kind:"pill", label:"Вход", latex:"X", x:48, y:218, width:182, height:80},
      {id:"q", kind:"tensor", label:"Запросы", latex:"Q=XW_Q", x:336, y:75, width:182, height:80},
      {id:"k", kind:"neural_network_layer", label:"Ключи", latex:"K=XW_K", x:336, y:218, width:182, height:80},
      {id:"v", kind:"circle", label:"Значения", latex:"V=XW_V", x:336, y:363, width:182, height:94},
      {id:"scores", kind:"rectangle", label:"Оценки", latex:"QK^{\\mathsf T}", x:626, y:218, width:182, height:80},
      {id:"output", kind:"matrix", label:"Выход", latex:"Y", x:920, y:218, width:182, height:80},
      {id:"duplicate-symbol", kind:"matrix", label:"W_Q", latex:"\\mathrm{W}_{Q}", x:920, y:343, width:182, height:80},
      {id:"duplicate-operator", kind:"rectangle", label:"softmax", latex:"\\operatorname{softmax}",
        x:920, y:452, width:182, height:80},
      {id:"tight-circle", kind:"circle", label:"Масштабирование", latex:"\\frac{1}{\\sqrt{d_k}}",
        x:900, y:560, width:96, height:96},
      {id:"tight-diamond", kind:"diamond", label:"Выбор специализированной ветви", latex:"\\operatorname{TopK}(g_i, 2)",
        x:900, y:675, width:160, height:90},
      {id:"q-proj", kind:"connector", source:"input", target:"q", latex:"W_Q"},
      {id:"k-proj", kind:"connector", source:"input", target:"k", latex:"W_K"},
      {id:"v-proj", kind:"connector", source:"input", target:"v", latex:"W_V"},
      {id:"q-score", kind:"connector", source:"q", target:"scores"},
      {id:"k-score", kind:"connector", source:"k", target:"scores"},
      {id:"v-output", kind:"connector", source:"v", target:"output", latex:"V", edge_role:"skip"},
      {id:"feedback", kind:"connector", source:"output", target:"scores",
        latex:"\\frac{\\partial L}{\\partial A_{ij}}", edge_role:"feedback"},
      {id:"scale", kind:"annotation", label:"Масштабируем оценки", latex:"\\\\frac{QK^{\\\\mathsf T}}{\\\\sqrt{d_k}}",
        x:626, y:313, width:182, height:55},
      {id:"equation", kind:"equation", label:"Веса A_{ij} и переход q(x_{t-1}|x_t)",
        latex:"\\begin{aligned}A &= \\operatorname{softmax}(S)\\\\Y &= AV\\end{aligned}",
        x:48, y:585, width:700, height:110},
      {id:"duplicate", kind:"equation", label:"q(x_t)=\\frac{a}{b}", latex:"q(x_t)=\\frac{a}{b}",
        x:48, y:710, width:700, height:90},
    ]}});
    expect(board.ok()).toBeTruthy();
    await page.addInitScript(session => localStorage.setItem("visual-tutor-session", session), id);
    await page.goto("/");
    const scene = page.getByRole("img", {name:"Объекты учебной доски"});
    await expect(scene.getByText("Проекции")).toBeVisible();
    await expect(scene.locator('[data-kind="connector"] path[marker-end]')).toHaveCount(7);
    await expect(scene.locator('[data-object="v-output"] path[marker-end]')).toHaveAttribute("d", / L.* C/);
    await expect(scene.locator('[data-edge-role="feedback"] path[marker-end]')).toHaveAttribute("stroke-dasharray", "7 5");
    await expect(scene.locator('[data-object="output"] .symbolic-matrix line')).toHaveCount(5);
    await expect(scene.locator('[data-object="output"] .object-label')).toContainText("Выход");
    for (const id of ["duplicate-symbol", "duplicate-operator"]) {
      await expect(scene.locator('[data-object="' + id + '"] .object-label-content > span')).toHaveCount(1);
    }
    await expect(scene.locator('[data-kind="tensor"] rect')).toHaveCount(2);
    await expect(scene.locator('[data-kind="neural_network_layer"] rect')).toHaveCount(4);
    for (const id of ["q","q-proj","scale","stage","feedback","output"]) {
      await expect(scene.locator('[data-object="' + id + '"] .katex')).toBeVisible();
    }
    await expect(scene.locator(".katex-error")).toHaveCount(0);
    await expect(scene.locator('[data-object="scale"] .mfrac')).toBeVisible();
    await expect(scene.locator('[data-object="equation"] .mtable')).toBeVisible();
    await expect(scene.locator('[data-object="equation"] .formula-panel-title .katex')).toHaveCount(2);
    await expect(scene.locator('[data-object="duplicate"] .katex')).toHaveCount(1);
    await expect(scene.locator('[data-object="duplicate"] .formula-panel-title')).toHaveCount(0);
    for (const [id, title] of [
      ["tight-circle", "Масштабирование"], ["tight-diamond", "Выбор специализированной ветви"],
    ]) {
      const node = scene.locator('[data-object="' + id + '"]');
      const caption = node.getByText(title, {exact:true});
      await expect(caption).toBeVisible();
      await expect(node.locator(".katex")).toBeVisible();
      await expect.poll(() => caption.evaluate(title => {
        const node = title.closest("[data-object]")!;
        const outline = node.querySelector("ellipse, polygon")!.getBoundingClientRect();
        const text = document.createRange();
        text.selectNodeContents(title);
        const boxes = [...text.getClientRects(), node.querySelector(".katex-html")!.getBoundingClientRect()];
        return Math.max(...boxes.flatMap(box =>
          [box.left, box.right].flatMap(x => [box.top, box.bottom].map(y => {
            const dx = Math.abs(2 * (x - outline.left) / outline.width - 1);
            const dy = Math.abs(2 * (y - outline.top) / outline.height - 1);
            return node.getAttribute("data-kind") === "diamond" ? dx + dy : Math.hypot(dx, dy);
          }))));
      })).toBeLessThan(1);
    }
    const arrows = await scene.locator('[data-object$="-proj"] path[marker-end]').evaluateAll(paths =>
      paths.map(path => path.getAttribute("d")));
    expect(new Set(arrows).size).toBe(3);
    await page.locator('section[aria-label="Доска"]').screenshot({path:info.outputPath("diagram.png")});
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(endpoint)).status()).toBe(204);
  }
});
