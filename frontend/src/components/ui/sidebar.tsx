import * as React from "react"
import { cva, type VariantProps } from "class-variance-authority"
import { Slot } from "radix-ui"

import { PHONE_MAX, useBreakpoint } from "@/hooks/use-breakpoint"
import { hasBlockingOverlay, hasOverlayOverSidebar, isTextWithItsOwnShortcuts } from "@/lib/shortcutScope"
import { cn } from "@/lib/utils"
import { MeridianSidebarIcon } from "@/components/icons/MeridianIcons"
import { Button } from "@/components/ui/button"
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet"
import { TooltipProvider } from "@/components/ui/tooltip"

const SIDEBAR_COOKIE_NAME = "sidebar:state"
const SIDEBAR_COOKIE_MAX_AGE = 60 * 60 * 24 * 7
const SIDEBAR_WIDTH = "var(--frame-sidebar)"
const SIDEBAR_WIDTH_MOBILE = "min(88vw, 22.5rem)"
/* 56: a row's icon sits 20 in and is 16 wide, so centred in 56 it stays where it was when the words go. */
const SIDEBAR_WIDTH_ICON = "3.5rem"
const SIDEBAR_KEYBOARD_SHORTCUT = "b"

type SidebarContextProps = {
  state: "expanded" | "collapsed"
  open: boolean
  setOpen: (open: boolean) => void
  openMobile: boolean
  setOpenMobile: (open: boolean) => void
  isMobileView: boolean
  toggleSidebar: () => void
}

const SidebarContext = React.createContext<SidebarContextProps | null>(null)

function useSidebar() {
  const context = React.useContext(SidebarContext)
  if (!context) {
    throw new Error("useSidebar must be used within a SidebarProvider.")
  }

  return context
}

function SidebarProvider({
  defaultOpen = true,
  open: openProp,
  onOpenChange: setOpenProp,
  className,
  style,
  children,
  ...props
}: React.ComponentProps<"div"> & {
  defaultOpen?: boolean
  open?: boolean
  onOpenChange?: (open: boolean) => void
}) {
  const isMobileView = useBreakpoint(PHONE_MAX)
  const [openMobile, setOpenMobile] = React.useState(false)
  // A wide window has no drawer. One left open here would come back by itself as the window narrows again.
  if (openMobile && !isMobileView) {
    setOpenMobile(false)
  }

  // This is the internal state of the sidebar.
  // We use openProp and setOpenProp for control from outside the component.
  const [_open, _setOpen] = React.useState(defaultOpen)
  const open = openProp ?? _open
  const setOpen = React.useCallback(
    (value: boolean | ((value: boolean) => boolean)) => {
      const openState = typeof value === "function" ? value(open) : value
      if (setOpenProp) {
        setOpenProp(openState)
      } else {
        _setOpen(openState)
      }

      // This sets the cookie to keep the sidebar state.
      document.cookie = `${SIDEBAR_COOKIE_NAME}=${openState}; path=/; max-age=${SIDEBAR_COOKIE_MAX_AGE}`
    },
    [setOpenProp, open]
  )

  // Helper to toggle the sidebar.
  const toggleSidebar = React.useCallback(() => {
    return isMobileView
      ? setOpenMobile((open) => !open)
      : setOpen((open) => !open)
  }, [isMobileView, setOpen, setOpenMobile])

  // Adds a keyboard shortcut to toggle the sidebar.
  React.useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== SIDEBAR_KEYBOARD_SHORTCUT || !(event.metaKey || event.ctrlKey)) {
        return
      }
      // In a note the same keys make a word bold. A one-line field has no use for them.
      const writes =
        isTextWithItsOwnShortcuts(event.target) && !(event.target instanceof HTMLInputElement)
      if (writes || (openMobile ? hasOverlayOverSidebar() : hasBlockingOverlay())) {
        return
      }
      event.preventDefault()
      toggleSidebar()
    }

    window.addEventListener("keydown", handleKeyDown)
    return () => window.removeEventListener("keydown", handleKeyDown)
  }, [openMobile, toggleSidebar])

  // We add a state so that we can do data-state="expanded" or "collapsed".
  // This makes it easier to style the sidebar with Tailwind classes.
  const state = open ? "expanded" : "collapsed"

  const contextValue = React.useMemo<SidebarContextProps>(
    () => ({
      state,
      open,
      setOpen,
      isMobileView,
      openMobile,
      setOpenMobile,
      toggleSidebar,
    }),
    [
      state,
      open,
      setOpen,
      isMobileView,
      openMobile,
      setOpenMobile,
      toggleSidebar,
    ]
  )

  return (
    <SidebarContext.Provider value={contextValue}>
      <TooltipProvider>
        <div
          data-slot="sidebar-wrapper"
          style={
            {
              "--sidebar-width": SIDEBAR_WIDTH,
              "--sidebar-width-icon": SIDEBAR_WIDTH_ICON,
              ...style,
            } as React.CSSProperties
          }
          className={cn(
            "group/sidebar-wrapper has-data-[variant=inset]:bg-sidebar flex min-h-svh w-full",
            className
          )}
          {...props}
        >
          {children}
        </div>
      </TooltipProvider>
    </SidebarContext.Provider>
  )
}

function Sidebar({
  side = "left",
  variant = "sidebar",
  collapsible = "offcanvas",
  className,
  children,
  ...props
}: React.ComponentProps<"div"> & {
  side?: "left" | "right"
  variant?: "sidebar" | "floating" | "inset"
  collapsible?: "offcanvas" | "icon" | "none"
}) {
  const { isMobileView, state, openMobile, setOpenMobile } = useSidebar()
  const closeMobileSidebarAfterClick = React.useCallback(() => {
    window.setTimeout(() => {
      setOpenMobile(false)
    }, 0)
  }, [setOpenMobile])
  const handleMobileSheetClickCapture = React.useCallback(
    (event: React.MouseEvent<HTMLDivElement>) => {
      if (!(event.target instanceof Element)) {
        return
      }
      if (event.target.closest('[data-sidebar-close-mobile="false"]')) {
        return
      }
      if (event.target.closest('[data-sidebar-close-mobile="true"]')) {
        closeMobileSidebarAfterClick()
      }
    },
    [closeMobileSidebarAfterClick]
  )

  // Folding hides whatever in the sidebar had the focus, so the keyboard goes on from the button that undoes it.
  const desktopRef = React.useRef<HTMLDivElement>(null)
  const drawnState = React.useRef(state)
  React.useLayoutEffect(() => {
    if (drawnState.current === state) {
      return
    }
    drawnState.current = state
    if (desktopRef.current?.contains(document.activeElement)) {
      desktopRef.current
        .querySelector<HTMLElement>(`[data-sidebar="trigger"][data-when="${state}"]`)
        ?.focus({ preventScroll: true })
    }
  }, [state])

  if (collapsible === "none") {
    return (
      <div
        data-slot="sidebar"
        className={cn(
          "bg-sidebar text-sidebar-foreground flex h-full w-(--sidebar-width) flex-col",
          className
        )}
        {...props}
      >
        {children}
      </div>
    )
  }

  if (isMobileView) {
    return (
      <Sheet open={openMobile} onOpenChange={setOpenMobile} {...props}>
        <SheetContent
          data-sidebar="sidebar"
          data-slot="sidebar"
          data-mobile="true"
          className={cn(
            "bg-sidebar text-sidebar-foreground h-dvh w-(--sidebar-width) max-w-none overflow-hidden p-0",
            className
          )}
          style={
            {
              "--sidebar-width": SIDEBAR_WIDTH_MOBILE,
            } as React.CSSProperties
          }
          side={side}
          showCloseButton={false}
          onEscapeKeyDown={(event) => {
            // In the rename field Escape leaves the field. A second one closes the drawer.
            if (event.target instanceof HTMLInputElement) {
              event.preventDefault()
            }
          }}
        >
          <SheetHeader className="sr-only">
            <SheetTitle>Navigation</SheetTitle>
            <SheetDescription>The places in Ultra and your chats.</SheetDescription>
          </SheetHeader>
          <div
            className="flex h-full w-full flex-col"
            onClickCapture={handleMobileSheetClickCapture}
          >
            {children}
          </div>
        </SheetContent>
      </Sheet>
    )
  }

  return (
    <div
      ref={desktopRef}
      className="group peer text-sidebar-foreground hidden md:block"
      data-state={state}
      data-collapsible={state === "collapsed" ? collapsible : ""}
      data-variant={variant}
      data-side={side}
      data-slot="sidebar"
    >
      {/* This is what handles the sidebar gap on desktop */}
      <div
        data-slot="sidebar-gap"
        className={cn(
          "relative w-(--sidebar-width) bg-transparent transition-[width] duration-(--motion-sidebar)",
          "group-data-[collapsible=offcanvas]:w-0",
          "group-data-[side=right]:rotate-180",
          variant === "floating" || variant === "inset"
            ? "group-data-[collapsible=icon]:w-[calc(var(--sidebar-width-icon)+(--spacing(4)))]"
            : "group-data-[collapsible=icon]:w-(--sidebar-width-icon)"
        )}
      />
      <div
        data-slot="sidebar-container"
        className={cn(
          "fixed inset-y-0 z-(--layer-nav) hidden h-svh w-(--sidebar-width) transition-[left,right,width] duration-(--motion-sidebar) md:flex",
          side === "left"
            ? "left-0 group-data-[collapsible=offcanvas]:left-[calc(var(--sidebar-width)*-1)]"
            : "right-0 group-data-[collapsible=offcanvas]:right-[calc(var(--sidebar-width)*-1)]",
          // Adjust the padding for floating and inset variants.
          variant === "floating" || variant === "inset"
            ? "p-2 group-data-[collapsible=icon]:w-[calc(var(--sidebar-width-icon)+(--spacing(4))+2px)]"
            : "group-data-[collapsible=icon]:w-(--sidebar-width-icon) group-data-[side=left]:border-r group-data-[side=right]:border-l",
          className
        )}
        {...props}
      >
        <div
          data-sidebar="sidebar"
          data-slot="sidebar-inner"
          className="bg-sidebar group-data-[variant=floating]:border-sidebar-border flex h-full w-full flex-col group-data-[variant=floating]:rounded-card group-data-[variant=floating]:border group-data-[variant=floating]:shadow-(--shadow)"
        >
          {children}
        </div>
      </div>
    </div>
  )
}

function SidebarTrigger({
  className,
  onClick,
  when,
  ...props
}: React.ComponentProps<typeof Button> & {
  /** The form of the sidebar this button is part of, when each form has its own. */
  when?: "expanded" | "collapsed"
}) {
  const { toggleSidebar } = useSidebar()

  return (
    <Button
      data-sidebar="trigger"
      data-slot="sidebar-trigger"
      data-when={when}
      variant="ghost"
      size="icon"
      className={className}
      onClick={(event) => {
        onClick?.(event)
        toggleSidebar()
      }}
      {...props}
    >
      <MeridianSidebarIcon closes={when === "expanded"} />
      <span className="sr-only">Toggle sidebar</span>
    </Button>
  )
}

const SidebarInset = React.forwardRef<HTMLElement, React.ComponentProps<"main">>(
  ({ className, ...props }, ref) => {
    return (
        <main
          ref={ref}
          data-slot="sidebar-inset"
          className={cn(
            "bg-background relative flex min-h-0 w-full flex-1 flex-col overflow-hidden",
            "md:peer-data-[variant=inset]:m-2 md:peer-data-[variant=inset]:ml-0 md:peer-data-[variant=inset]:rounded-panel md:peer-data-[variant=inset]:peer-data-[state=collapsed]:ml-2",
            className
          )}
          {...props}
        />
    )
  }
)
SidebarInset.displayName = "SidebarInset"

function SidebarHeader({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="sidebar-header"
      data-sidebar="header"
      className={cn("flex flex-col gap-2 p-2", className)}
      {...props}
    />
  )
}

function SidebarContent({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="sidebar-content"
      data-sidebar="content"
      className={cn(
        "flex min-h-0 flex-1 flex-col gap-2 overflow-auto group-data-[collapsible=icon]:overflow-hidden",
        className
      )}
      {...props}
    />
  )
}

function SidebarGroup({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="sidebar-group"
      data-sidebar="group"
      className={cn("relative flex w-full min-w-0 flex-col px-2", className)}
      {...props}
    />
  )
}

function SidebarGroupLabel({
  className,
  asChild = false,
  ...props
}: React.ComponentProps<"div"> & { asChild?: boolean }) {
  const Comp = asChild ? Slot.Root : "div"

  return (
    <Comp
      data-slot="sidebar-group-label"
      data-sidebar="group-label"
      className={cn(
        "flex h-7 shrink-0 items-center px-3 text-caption font-medium text-muted-foreground",
        className
      )}
      {...props}
    />
  )
}

function SidebarMenu({ className, ...props }: React.ComponentProps<"ul">) {
  return (
    <ul
      data-slot="sidebar-menu"
      data-sidebar="menu"
      className={cn("flex w-full min-w-0 flex-col gap-0.5 max-md:gap-0", className)}
      {...props}
    />
  )
}

function SidebarMenuItem({ className, ...props }: React.ComponentProps<"li">) {
  return (
    <li
      data-slot="sidebar-menu-item"
      data-sidebar="menu-item"
      className={cn("group/menu-item relative", className)}
      {...props}
    />
  )
}

const sidebarMenuButtonVariants = cva(
  [
    "peer/menu-button flex w-full items-center gap-2 overflow-hidden rounded-row px-3 text-left text-action text-foreground outline-none transition-[background-color,color] hover:bg-(--fill-1) active:bg-(--fill-2) disabled:pointer-events-none disabled:opacity-(--disabled) aria-disabled:pointer-events-none aria-disabled:opacity-(--disabled) data-[active=true]:bg-(--fill-2) [&[aria-haspopup][aria-expanded=true]]:bg-(--fill-2) [&>span:last-child]:truncate [&>svg]:size-4 [&>svg]:shrink-0 [&>svg]:text-ink-secondary focus-visible:outline-2 focus-visible:outline-solid focus-visible:-outline-offset-2",
    // Room for a SidebarMenuAction at the row's end. One that shows itself on hover takes the room only then.
    // The row looks at its neighbour, not at the item around both (`group-has-…`): that would have Chrome work
    // out the style of the whole page again each time a menu, a tooltip or a dialog comes or goes.
    "has-[~[data-sidebar=menu-action]]:pr-9 max-md:has-[~[data-sidebar=menu-action]]:pr-11",
    "md:pointer-fine:has-[~[data-reveal=hover]]:pr-3",
    "md:pointer-fine:group-hover/menu-item:has-[~[data-reveal=hover]]:pr-9 md:pointer-fine:focus-visible:has-[~[data-reveal=hover]]:pr-9 md:pointer-fine:has-[~[data-reveal=hover]:is(:focus-visible,[aria-expanded=true])]:pr-9",
  ],
  {
    variants: {
      variant: {
        default: "",
        outline: "border border-line-strong",
      },
      size: {
        default: "h-(--control)",
        sm: "h-(--control-in) text-small",
        lg: "h-13",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
)

function SidebarMenuButton({
  asChild = false,
  isActive = false,
  variant = "default",
  size = "default",
  className,
  ...props
}: React.ComponentProps<"button"> & {
  asChild?: boolean
  isActive?: boolean
} & VariantProps<typeof sidebarMenuButtonVariants>) {
  const Comp = asChild ? Slot.Root : "button"

  return (
    <Comp
      data-slot="sidebar-menu-button"
      data-sidebar="menu-button"
      data-size={size}
      data-active={isActive}
      className={cn(sidebarMenuButtonVariants({ variant, size }), className)}
      {...props}
    />
  )
}

function SidebarMenuAction({
  className,
  asChild = false,
  showOnHover = false,
  ...props
}: React.ComponentProps<"button"> & {
  asChild?: boolean
  showOnHover?: boolean
}) {
  const Comp = asChild ? Slot.Root : "button"

  return (
    <Comp
      data-slot="sidebar-menu-action"
      data-sidebar="menu-action"
      data-reveal={showOnHover ? "hover" : undefined}
      className={cn(
        "absolute top-1/2 right-1 flex size-(--control-in) -translate-y-1/2 items-center justify-center rounded-(--corner-in) p-0 text-ink-secondary outline-none transition-[background-color,color,opacity] hover:bg-(--fill-1) hover:text-foreground active:bg-(--fill-2) aria-expanded:bg-(--fill-2) aria-expanded:text-foreground [&>svg]:size-4 [&>svg]:shrink-0 focus-visible:outline-2 focus-visible:outline-solid focus-visible:-outline-offset-2",
        // A finger gets 4 more all round, so 36 answers as 44.
        "pointer-coarse:after:absolute pointer-coarse:after:-inset-1",
        // A mouse and a keyboard bring it up; a finger cannot hover, so there it is always shown.
        showOnHover &&
          "md:pointer-fine:opacity-0 md:pointer-fine:group-hover/menu-item:opacity-100 md:pointer-fine:peer-focus-visible/menu-button:opacity-100 md:pointer-fine:focus-visible:opacity-100 md:pointer-fine:aria-expanded:opacity-100",
        className
      )}
      {...props}
    />
  )
}

// Spreadable prop bags for the mobile sheet's tap-to-close behavior (consumed by
// the data-sidebar-close-mobile click handling above).
const mobileSidebarCloseProps = {
  "data-sidebar-close-mobile": "true",
} as const

const mobileSidebarKeepOpenProps = {
  "data-sidebar-close-mobile": "false",
} as const

export {
  mobileSidebarCloseProps,
  mobileSidebarKeepOpenProps,
  Sidebar,
  SidebarContent,
  SidebarGroup,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuAction,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarTrigger,
  useSidebar,
}
