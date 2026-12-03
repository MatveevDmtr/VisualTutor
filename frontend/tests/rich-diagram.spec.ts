import { expect, test } from "@playwright/test";

test("render branched diagram, math on three surfaces, and the section frame", async ({page, request}, info) => {
  const lesson = await request.post("/api/sessions", {data:{title:"Diagram layout verification"}});
  expect(lesson.status()).toBe(201);
  const {id} = await lesson.json();
  const endpoint = "/api/sessions/" + id;
  try {
    const board = await request.patch(endpoint + "/board", {data:{op:"add", elements:[
      {id:"stage", kind:"group", label:"Проекции", x:20, y:35, width:810, height:445, members:["input","q","k","v","scores"]},
      {id:"input", kind:"pill", label:"Вход", latex:"X", x:48, y:218, width:182, height:80},
      {id:"q", kind:"tensor", label:"Запросы", latex:"Q=XW_Q", x:336, y:75, width:182, height:80},
      {id:"k", kind:"neural_network_layer", label:"Ключи", latex:"K=XW_K", x:336, y:218, width:182, height:80},
      {id:"v", kind:"circle", label:"Значения", latex:"V=XW_V", x:336, y:363, width:182, height:94},
      {id:"scores", kind:"rectangle", label:"Оценки", latex:"QK^{\\mathsf T}", x:626, y:218, width:182, height:80},
      {id:"output", kind:"pill", label:"Выход", x:920, y:218, width:182, height:80},
      {id:"q-proj", kind:"connector", source:"input", target:"q", latex:"W_Q"},
      {id:"k-proj", kind:"connector", source:"input", target:"k", latex:"W_K"},
      {id:"v-proj", kind:"connector", source:"input", target:"v", latex:"W_V"},
      {id:"q-score", kind:"connector", source:"q", target:"scores"},
      {id:"k-score", kind:"connector", source:"k", target:"scores"},
      {id:"v-output", kind:"connector", source:"v", target:"output", latex:"V"},
      {id:"scale", kind:"annotation", label:"Масштабируем оценки", latex:"\\\\frac{QK^{\\\\mathsf T}}{\\\\sqrt{d_k}}",
        x:626, y:313, width:182, height:55},
    ]}});
    expect(board.ok()).toBeTruthy();
    await page.addInitScript(session => localStorage.setItem("visual-tutor-session", session), id);
    await page.goto("/");
    const scene = page.getByRole("img", {name:"Объекты учебной доски"});
    await expect(scene.getByText("Проекции")).toBeVisible();
    await expect(scene.locator('[data-kind="connector"] path[marker-end]')).toHaveCount(6);
    await expect(scene.locator('[data-object="v-output"] path[marker-end]')).toHaveAttribute("d", / L.* C/);
    await expect(scene.locator('[data-kind="tensor"] rect')).toHaveCount(2);
    await expect(scene.locator('[data-kind="neural_network_layer"] rect')).toHaveCount(4);
    for (const id of ["q","q-proj","scale"]) {
      await expect(scene.locator('[data-object="' + id + '"] .katex')).toBeVisible();
    }
    await expect(scene.locator(".katex-error")).toHaveCount(0);
    await expect(scene.locator('[data-object="scale"] .mfrac')).toBeVisible();
    const arrows = await scene.locator('[data-object$="-proj"] path[marker-end]').evaluateAll(paths =>
      paths.map(path => path.getAttribute("d")));
    expect(new Set(arrows).size).toBe(3);
    await page.locator('section[aria-label="Доска"]').screenshot({path:info.outputPath("diagram.png")});
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(endpoint)).status()).toBe(204);
  }
});
