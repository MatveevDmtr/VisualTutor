import { expect, test } from "vitest";
import { normalizeMath } from "./Answer";

test("normalize inline and display math outside code", () => {
  expect(normalizeMath("Use \\(x_i\\) now. $$x_i = 2$$")).toBe(
    "Use $x_i$ now. \n\n$$\nx_i = 2\n$$\n\n",
  );
  const example = "Example \x60\\(x_i\\)\x60:\n\n~~~latex\n\\[x_i = 2\\]\n~~~";
  expect(normalizeMath(example)).toBe(example);
});

test("normalize bare indices in a transcript and preserve code and explicit math", () => {
  expect(normalizeMath("x_t, v_theta, x_{t+1}, $g_i$, `x_t` и flow_matching.", true)).toBe(
    "$x_t$, $v_{\\theta}$, $x_{t+1}$, $g_i$, `x_t` и flow_matching.",
  );
});
