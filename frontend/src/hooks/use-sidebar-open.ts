import { useState } from "react";

import { useMedia } from "./use-breakpoint";

/** Such as a phone held sideways. */
const LOW_WINDOW = "(max-height: 479.98px) and (max-width: 1079.98px)";

/** Whether the sidebar shows its words, and how to change that. A low window needs their room for what
 *  the screen is about, so the sidebar starts folded there. What is chosen holds for windows of one kind. */
export function useSidebarOpen() {
  const inOthers = useState(true);
  const inLowOnes = useState(false);
  return useMedia(LOW_WINDOW) ? inLowOnes : inOthers;
}
