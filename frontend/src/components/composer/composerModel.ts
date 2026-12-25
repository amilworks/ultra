import { focusCameFromKeyboard } from "@/lib/focusSource";

/* The composer's explicit states. Everything the layout does is a function of
   these few values — no CSS attribute cascade decides geometry on its own. */

export type ComposerStage = "rest" | "composing" | "running";
export type ComposerLayout = "desktop" | "phone";

export type ComposerStageInputs = {
  running: boolean;
  focused: boolean;
  hasText: boolean;
  hasTokens: boolean;
  hasFiles: boolean;
  hasWorkflow: boolean;
  menuOpen: boolean;
  welcomeStage: boolean;
};

export const deriveComposerStage = (inputs: ComposerStageInputs): ComposerStage => {
  if (inputs.running) {
    return "running";
  }
  if (
    inputs.focused ||
    inputs.hasText ||
    inputs.hasTokens ||
    inputs.hasFiles ||
    inputs.hasWorkflow ||
    inputs.menuOpen ||
    inputs.welcomeStage
  ) {
    return "composing";
  }
  return "rest";
};

export type ComposerPlaceholderInputs = {
  welcomeStage: boolean;
  readMode: boolean;
  running: boolean;
  hasTokens: boolean;
  hasFiles: boolean;
  phone: boolean;
};

export const composerPlaceholder = (inputs: ComposerPlaceholderInputs): string => {
  if (inputs.readMode && !inputs.running) {
    return "Just start typing";
  }
  if (inputs.running) {
    return "Steer this run, or queue for after";
  }
  return "Ask Ultra…";
};

/** Focus goes back to the text when what had it is gone, except after a tap on a touch screen: that would raise
    its keyboard unasked, over the answer. A tablet and a phone on its side are as wide as a desktop window, so
    the pointer decides and not the width. */
export const textTakesFocusBack = (): boolean =>
  focusCameFromKeyboard() || window.matchMedia("(pointer: fine)").matches;

/** The @ picker's desktop width; the anchor is clamped so it never overflows the surface. */
export const COMPOSER_MENTION_WIDTH = 440;

export const clampMentionAnchor = (left: number, hostWidth: number): number =>
  Math.max(0, Math.min(left, Math.max(0, hostWidth - COMPOSER_MENTION_WIDTH)));
