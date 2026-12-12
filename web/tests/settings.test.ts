// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import AboutPage from "@/app/about/page";
import { SettingsMenu } from "@/components/SettingsMenu";
import { TopBar } from "@/components/TopBar";
import { applyTheme, readTheme, saveTheme, THEME_KEY, THEME_SCRIPT } from "@/lib/theme";

const gear = () => screen.getByRole("button", { name: "Settings" });
const menu = () => screen.queryByRole("dialog", { name: "Settings" });
const pressed = (name: string) => screen.getByRole("button", { name }).getAttribute("aria-pressed");

beforeEach(() => {
  localStorage.clear();
  document.documentElement.removeAttribute("data-theme");
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("gear menu", () => {
  it("opens with Theme, Language (English) and Send feedback (coming soon, no link)", () => {
    render(createElement(SettingsMenu));
    expect(menu()).toBeNull();
    fireEvent.click(gear());
    expect(gear().getAttribute("aria-expanded")).toBe("true");
    const text = menu()?.textContent ?? "";
    expect(text).toContain("Theme");
    expect(text).toContain("LanguageEnglish");
    expect(text).toContain("Send feedback");
    expect(text).toContain("Coming soon");
    expect(menu()?.innerHTML).not.toMatch(/mailto:|@/);
  });

  it("Escape closes it and puts focus back on the gear", () => {
    render(createElement(SettingsMenu));
    fireEvent.click(gear());
    fireEvent.keyDown(document, { key: "Escape" });
    expect(menu()).toBeNull();
    expect(document.activeElement).toBe(gear());
  });

  it("a click outside closes it; a click inside does not", () => {
    render(createElement("div", null, createElement("p", null, "outside"), createElement(SettingsMenu)));
    fireEvent.click(gear());
    fireEvent.mouseDown(screen.getByRole("button", { name: "Dark" }));
    expect(menu()).not.toBeNull();
    fireEvent.mouseDown(screen.getByText("outside"));
    expect(menu()).toBeNull();
  });
});

describe("theme", () => {
  it("defaults to System", () => {
    render(createElement(SettingsMenu));
    fireEvent.click(gear());
    expect(pressed("System")).toBe("true");
    expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  });

  it("Dark is applied and saved, and read back after a reload", () => {
    render(createElement(SettingsMenu));
    fireEvent.click(gear());
    fireEvent.click(screen.getByRole("button", { name: "Dark" }));
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(localStorage.getItem(THEME_KEY)).toBe("dark");
    cleanup();
    render(createElement(SettingsMenu));
    fireEvent.click(gear());
    expect(pressed("Dark")).toBe("true");
  });

  it("System removes the attribute so the CSS follows the OS", () => {
    applyTheme(document.documentElement, "light");
    applyTheme(document.documentElement, "system");
    expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  });

  it("storage blocked: System, no error, and choosing still applies the theme", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("blocked"); });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("blocked"); });
    expect(readTheme(localStorage)).toBe("system");
    expect(() => saveTheme(localStorage, "dark")).not.toThrow();
    render(createElement(SettingsMenu));
    fireEvent.click(gear());
    expect(pressed("System")).toBe("true");
    fireEvent.click(screen.getByRole("button", { name: "Light" }));
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
  });

  it("ignores a junk saved value", () => {
    localStorage.setItem(THEME_KEY, "purple");
    expect(readTheme(localStorage)).toBe("system");
  });

  it("the head script applies a saved choice before paint and survives blocked storage", () => {
    localStorage.setItem(THEME_KEY, "dark");
    new Function(THEME_SCRIPT)();
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("blocked"); });
    expect(() => new Function(THEME_SCRIPT)()).not.toThrow();
  });
});

describe("About page", () => {
  it("renders the agreed sections and the GitHub link, with no email anywhere", () => {
    const html = renderToStaticMarkup(createElement(AboutPage));
    for (const heading of ["About ScienceFit", "How it works", "Guardrails", "Honest limits", "Privacy", "About me"]) {
      expect(html).toContain(heading);
    }
    expect(html).toContain(
      "ScienceFit is an AI chatbot that answers questions about resistance training (sets, reps, rest, muscle growth",
    );
    expect(html).toContain("I&#x27;m Ramana Bhaskar Kosuru. I built ScienceFit. The code is on");
    expect(html).not.toContain("solo project");
    expect(html).not.toContain("ScienceFit AI");
    expect(html).toContain('href="https://github.com/rbhaskar-kosuru/ScienceFit"');
    expect(html).not.toMatch(/mailto:|@/);
    expect(html).toContain("100 papers");
  });

  it("has a Privacy section (id=privacy) with the log rules and the full medical note", () => {
    render(createElement(AboutPage));
    const privacy = document.getElementById("privacy");
    const text = privacy?.textContent ?? "";
    expect(text).toContain("Questions are logged for 7 days to improve the service.");
    expect(text).toContain("No IPs or accounts are stored.");
    expect(text).toContain("Only the owner can see the logs.");
    expect(text).toContain("Not medical advice. For a health condition, injury or pain, see a doctor or physiotherapist.");
  });

  it("top row: no About link (desktop or phone menu); Back to chat goes to /", () => {
    render(createElement(AboutPage));
    const top = document.querySelector("header.topbar") as HTMLElement;
    expect(top.textContent).not.toContain("About ScienceFit");
    const back = screen.getByRole("link", { name: "← Back to chat" });
    expect(back.getAttribute("href")).toBe("/");
    expect(top.contains(back)).toBe(true);
    expect(screen.getAllByRole("link", { name: /GitHub/ }).length).toBeGreaterThan(0);
    fireEvent.click(gear());
    expect(menu()?.textContent).not.toContain("About");
  });

  it("the chat page's top row still links to /about, on desktop and in the phone menu", () => {
    render(createElement(TopBar));
    expect(screen.queryByText("← Back to chat")).toBeNull();
    fireEvent.click(gear());
    const abouts = screen.getAllByRole("link", { name: "About ScienceFit" });
    expect(abouts).toHaveLength(2);
    for (const link of abouts) expect(link.getAttribute("href")).toBe("/about");
  });
});
