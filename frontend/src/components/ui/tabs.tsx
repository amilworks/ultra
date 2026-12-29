import * as React from "react";
import { Tabs as TabsPrimitive } from "radix-ui";

import { cn } from "@/lib/utils";

function Tabs({ ...props }: React.ComponentProps<typeof TabsPrimitive.Root>) {
  return <TabsPrimitive.Root data-slot="tabs" {...props} />;
}

/* Three looks, for three jobs. `line` is for the pages inside a screen: labels on a hairline, the open one
   underlined. `segment` is for a few views of the same thing: a track, the open one lighter than it. It cannot
   scroll. On the narrowest screens, up to 360 wide, its labels stand closer, and those of five views on every
   phone. Where the browser's letters are very large they take a second line. `rows` is a list of pages beside
   what they show, drawn as sidebar rows; give its Tabs a vertical orientation. */
type TabsLook = "line" | "segment" | "rows";
const TabsLookContext = React.createContext<TabsLook>("line");

const LIST_LOOK: Record<TabsLook, string> = {
  // The hairline is painted, not a border, so it never moves the labels. The first label starts on the
  // gutter and its hit area hangs outside. The list hangs with it, because it scrolls and so clips: at the
  // gutter it would cut the first tab and its focus ring.
  line: "-ml-(--tab-pad) flex h-(--tabs) w-[calc(100%+var(--tab-pad))] items-stretch justify-start overflow-x-auto bg-[linear-gradient(var(--line),var(--line))] bg-[length:calc(100%-var(--tab-pad))_1px] bg-right-bottom bg-no-repeat [scrollbar-width:none]! [--tab-pad:--spacing(3)] max-md:[--tab-pad:--spacing(2)]",
  segment:
    "inline-flex min-h-(--control) w-fit max-w-full flex-wrap items-center gap-0.5 rounded-(--corner) bg-(--fill-1) p-1 [--tab-pad:--spacing(3)] max-[361px]:gap-0 max-[361px]:[--tab-pad:--spacing(1.5)] max-[441px]:has-[>:nth-child(5)]:[--tab-pad:--spacing(1.5)]",
  rows: "flex flex-col gap-0.5",
};

const TRIGGER_LOOK: Record<TabsLook, string> = {
  line: "rounded-card px-(--tab-pad) text-action text-muted-foreground hover:text-foreground data-[state=active]:text-foreground after:absolute after:inset-x-(--tab-pad) after:bottom-0 after:h-0.5 after:bg-foreground after:opacity-0 data-[state=active]:after:opacity-100 focus-visible:-outline-offset-6",
  segment:
    "h-(--control-in) gap-1 rounded-(--corner-in) border border-transparent bg-clip-padding px-(--tab-pad) text-small font-medium text-foreground data-[state=active]:border-raised-edge data-[state=active]:bg-segment-on focus-visible:-outline-offset-2 pointer-coarse:min-w-10.5 pointer-coarse:after:absolute pointer-coarse:after:inset-(--touch-inset)",
  rows: "h-(--control) justify-start gap-2 rounded-row px-3 text-action text-foreground hover:bg-(--fill-1) active:bg-(--fill-2) data-[state=active]:bg-(--fill-2) [&_svg]:text-ink-secondary focus-visible:-outline-offset-2",
};

function TabsList({
  className,
  variant = "line",
  ...props
}: React.ComponentProps<typeof TabsPrimitive.List> & { variant?: TabsLook }) {
  return (
    <TabsLookContext.Provider value={variant}>
      <TabsPrimitive.List
        data-slot="tabs-list"
        data-variant={variant}
        className={cn(LIST_LOOK[variant], className)}
        {...props}
      />
    </TabsLookContext.Provider>
  );
}

function TabsTrigger({ className, ...props }: React.ComponentProps<typeof TabsPrimitive.Trigger>) {
  const look = React.useContext(TabsLookContext);
  return (
    <TabsPrimitive.Trigger
      data-slot="tabs-trigger"
      className={cn(
        "relative inline-flex shrink-0 items-center justify-center whitespace-nowrap transition-[color,background-color,border-color] disabled:pointer-events-none disabled:opacity-(--disabled) focus-visible:outline-2 focus-visible:outline-solid [&_svg]:size-4 [&_svg]:shrink-0",
        TRIGGER_LOOK[look],
        className
      )}
      {...props}
    />
  );
}

function TabsContent({ className, ...props }: React.ComponentProps<typeof TabsPrimitive.Content>) {
  return (
    <TabsPrimitive.Content
      data-slot="tabs-content"
      className={cn(
        "focus-visible:outline-2 focus-visible:outline-solid focus-visible:-outline-offset-2",
        className
      )}
      {...props}
    />
  );
}

export { Tabs, TabsContent, TabsList, TabsTrigger };
