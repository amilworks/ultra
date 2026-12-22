import { useId, useMemo, useRef, useState } from "react";
import { Check } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { SearchField } from "@/components/ui/field";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

export const MAX_COMPOSITE_CHANNELS = 8;

const MAX_INLINE_CHANNELS = 12;
// The height of a large control, so a finger can take a row on a phone too.
const CHANNEL_ROW_HEIGHT = 44;
const CHANNEL_BROWSER_HEIGHT = 320;
const CHANNEL_BROWSER_OVERSCAN = 2;

type ChannelControlsProps = {
  channelNames: string[];
  channelColors: string[];
  selectedIndices: number[];
  canEditColor: boolean;
  singleChannelMode: boolean;
  portalContainer?: HTMLElement | null;
  onToggleChannel: (index: number, active: boolean) => void;
  onSetChannelColor: (index: number, hex: string) => void;
};

type ChannelLabel = {
  name: string;
  meta: string;
};

const splitChannelLabel = (label: string): ChannelLabel => {
  const dash = label.lastIndexOf(" - ");
  return dash > 0
    ? { name: label.slice(0, dash), meta: label.slice(dash + 3) }
    : { name: label, meta: "" };
};

const ChannelSwatch = ({ color }: { color: string }) => (
  <span
    className="size-3 shrink-0 rounded-mark border border-line-strong"
    style={{ backgroundColor: color }}
    aria-hidden="true"
  />
);

/* One channel: its colour, its name, and a check while it is part of the picture. Two stains can share a long
   beginning, so a name wraps; in the list of the dialog, where every row has one height, it has two lines. */
const ChannelLine = ({
  index,
  label,
  color,
  active,
  disabled,
  disabledDescriptionId,
  canEditColor,
  portalContainer,
  onToggleChannel,
  onSetChannelColor,
}: {
  index: number;
  label: string;
  color: string;
  active: boolean;
  disabled: boolean;
  disabledDescriptionId: string;
  canEditColor: boolean;
} & Pick<ChannelControlsProps, "portalContainer" | "onToggleChannel" | "onSetChannelColor">) => {
  const { name, meta } = splitChannelLabel(label);
  return (
    <>
      {canEditColor ? (
        <Popover>
          <PopoverTrigger asChild>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              aria-label={`Edit ${name}, source channel ${index} color`}
              disabled={disabled}
            >
              <ChannelSwatch color={color} />
            </Button>
          </PopoverTrigger>
          <PopoverContent
            container={portalContainer}
            align="start"
            aria-label={`Color of ${name}`}
            className="flex w-auto items-center justify-between gap-4"
          >
            <span>{name}</span>
            <input
              type="color"
              className="viewer-channel-color"
              aria-label={`${name}, source channel ${index} color`}
              value={color}
              onChange={(event) => onSetChannelColor(index, event.target.value)}
            />
          </PopoverContent>
        </Popover>
      ) : (
        <span className="grid size-(--control) shrink-0 place-items-center">
          <ChannelSwatch color={color} />
        </span>
      )}
      <Button
        type="button"
        variant="ghost"
        className="h-auto min-h-(--control) min-w-0 flex-1 justify-start px-2 py-0.5 text-left text-body whitespace-normal"
        aria-pressed={active}
        aria-label={`${name}, source channel ${index}`}
        aria-describedby={disabled ? disabledDescriptionId : undefined}
        disabled={disabled}
        onClick={() => onToggleChannel(index, active)}
      >
        <span className="min-w-0 wrap-anywhere in-data-viewer-channel-row:line-clamp-2">{name}</span>
        <span className="ml-auto shrink-0 text-small text-ink-secondary tabular-nums">{meta || `C${index}`}</span>
        <Check aria-hidden="true" className={active ? undefined : "invisible"} />
      </Button>
    </>
  );
};

export function ChannelControls({
  channelNames,
  channelColors,
  selectedIndices,
  canEditColor,
  singleChannelMode,
  portalContainer,
  onToggleChannel,
  onSetChannelColor,
}: ChannelControlsProps) {
  const [browserOpen, setBrowserOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [scrollTop, setScrollTop] = useState(0);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const capStatusId = useId();
  const selectedChannels = useMemo(
    () => {
      const normalized: number[] = [];
      const seen = new Set<number>();
      for (const index of selectedIndices) {
        if (
          !Number.isFinite(index) ||
          !Number.isInteger(index) ||
          index < 0 ||
          index >= channelNames.length ||
          seen.has(index)
        ) {
          continue;
        }
        normalized.push(index);
        seen.add(index);
        if (normalized.length === MAX_COMPOSITE_CHANNELS) {
          break;
        }
      }
      return normalized;
    },
    [channelNames.length, selectedIndices],
  );
  const selectedSet = useMemo(() => new Set(selectedChannels), [selectedChannels]);
  const normalizedQuery = query.trim().toLocaleLowerCase();
  const filteredChannels = useMemo(
    () =>
      channelNames
        .map((label, index) => ({ index, label }))
        .filter(({ index, label }) => {
          if (!normalizedQuery) {
            return true;
          }
          return `${label} ${index} ${index + 1} c${index}`
            .toLocaleLowerCase()
            .includes(normalizedQuery);
        }),
    [channelNames, normalizedQuery],
  );

  const resetBrowserScroll = () => {
    setScrollTop(0);
    if (viewportRef.current) {
      viewportRef.current.scrollTop = 0;
    }
  };

  const browserHeight = Math.min(
    CHANNEL_BROWSER_HEIGHT,
    Math.max(CHANNEL_ROW_HEIGHT, filteredChannels.length * CHANNEL_ROW_HEIGHT),
  );
  const mountedRowLimit = Math.ceil(browserHeight / CHANNEL_ROW_HEIGHT) +
    CHANNEL_BROWSER_OVERSCAN * 2;
  const firstVisibleIndex = Math.min(
    Math.max(0, filteredChannels.length - mountedRowLimit),
    Math.max(
      0,
      Math.floor(scrollTop / CHANNEL_ROW_HEIGHT) - CHANNEL_BROWSER_OVERSCAN,
    ),
  );
  const lastVisibleIndex = Math.min(
    filteredChannels.length,
    firstVisibleIndex + mountedRowLimit,
  );
  const visibleChannels = filteredChannels.slice(firstVisibleIndex, lastVisibleIndex);
  const atCompositeLimit =
    !singleChannelMode && selectedChannels.length >= MAX_COMPOSITE_CHANNELS;
  const capExplanation = atCompositeLimit
    ? `Maximum ${MAX_COMPOSITE_CHANNELS} channels selected. Remove a selected channel to choose another.`
    : "";

  const lineProps = (index: number) => {
    const active = selectedSet.has(index);
    return {
      index,
      label: channelNames[index],
      color: channelColors[index],
      active,
      disabled: atCompositeLimit && !active,
      disabledDescriptionId: capStatusId,
      canEditColor,
      portalContainer,
      onToggleChannel,
      onSetChannelColor,
    };
  };
  const capNote = (
    <p
      id={capStatusId}
      role="status"
      aria-live="polite"
      className={atCompositeLimit ? "text-caption text-muted-foreground" : "sr-only"}
    >
      {capExplanation}
    </p>
  );
  const inline = channelNames.length <= MAX_INLINE_CHANNELS;
  const shownChannels = inline ? channelNames.map((_label, index) => index) : selectedChannels;

  return (
    <div className="grid min-w-0 gap-1" data-viewer-channel-controls="true" role="group" aria-label="Channels">
      {shownChannels.map((index) => (
        <div key={index} className="-ml-2 flex min-w-0 items-center" data-viewer-channel-chip="true">
          <ChannelLine {...lineProps(index)} />
        </div>
      ))}
      {inline ? (
        capNote
      ) : (
        <Dialog
          open={browserOpen}
          onOpenChange={(open) => {
            setBrowserOpen(open);
            if (!open) {
              setQuery("");
              resetBrowserScroll();
            }
          }}
        >
          <DialogTrigger asChild>
            <Button
              type="button"
              variant="outline"
              className="mt-1 justify-between"
              aria-label={`Choose channels, ${selectedChannels.length} selected of ${channelNames.length}`}
            >
              Choose channels
              <span className="text-ink-secondary tabular-nums">
                {selectedChannels.length} of {channelNames.length}
              </span>
            </Button>
          </DialogTrigger>
          <DialogContent
            portalContainer={portalContainer}
            onOpenAutoFocus={(event) => {
              event.preventDefault();
              searchRef.current?.focus();
            }}
          >
            <DialogHeader>
              <DialogTitle>Channels</DialogTitle>
              <DialogDescription>
                {singleChannelMode
                  ? "Choose one signal to view."
                  : `Combine up to ${MAX_COMPOSITE_CHANNELS} signals.`}
              </DialogDescription>
            </DialogHeader>
            <SearchField
              ref={searchRef}
              value={query}
              onChange={(event) => {
                setQuery(event.target.value);
                resetBrowserScroll();
              }}
              onClear={() => {
                setQuery("");
                resetBrowserScroll();
                searchRef.current?.focus();
              }}
              placeholder={`Search ${channelNames.length} channels`}
              aria-label="Search channels"
              autoComplete="off"
            />
            <div
              ref={viewportRef}
              className="viewer-channel-catalog"
              style={{ height: browserHeight }}
              role="group"
              aria-label="Channel catalog"
              tabIndex={0}
              onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)}
            >
              {filteredChannels.length > 0 ? (
                <div className="relative" style={{ height: filteredChannels.length * CHANNEL_ROW_HEIGHT }}>
                  {visibleChannels.map(({ index }, visibleOffset) => (
                    <div
                      key={index}
                      className="absolute inset-x-0 top-0 flex items-center"
                      data-viewer-channel-row="true"
                      style={{
                        height: CHANNEL_ROW_HEIGHT,
                        transform: `translateY(${(firstVisibleIndex + visibleOffset) * CHANNEL_ROW_HEIGHT}px)`,
                      }}
                    >
                      <ChannelLine {...lineProps(index)} />
                    </div>
                  ))}
                </div>
              ) : (
                <p className="grid h-full place-items-center text-muted-foreground" role="status">
                  No matching channels
                </p>
              )}
            </div>
            <div className="grid gap-1 text-caption text-muted-foreground tabular-nums">
              <p role="status">
                {filteredChannels.length} matching, {selectedChannels.length} selected
              </p>
              {capNote}
            </div>
          </DialogContent>
        </Dialog>
      )}
    </div>
  );
}
