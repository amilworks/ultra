/** All channels of a file that has many of them, to choose from. */
import { useId } from "react";
import { Check, ChevronDown } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { channelName } from "../../model/source";
import { MOST_CHANNELS, tidyChannels, toggleChannel } from "../../model/state";
import { useStore } from "../../store";
import { useLens } from "../context";

/** Finds a channel by any part of its name, and leaves the order as it is. */
const finds = (_: string, words: string, [name]: string[] = []): number =>
  name.toLowerCase().includes(words.trim().toLowerCase()) ? 1 : 0;

export function ChooseChannels() {
  const { session, portal } = useLens();
  const { file } = session;
  const { channels } = file.opened.info;
  const shown = useStore(session.state, (state) => state.shown);
  const isFull = shown.length >= MOST_CHANNELS;
  const reasonId = useId();
  return (
    <Popover
      onOpenChange={(isOpen) => {
        if (isOpen) session.apply(tidyChannels());
      }}
    >
      <PopoverTrigger asChild>
        <Button type="button" variant="outline">
          Choose channels{" "}
          <span className="ml-auto text-small text-ink-secondary tabular-nums">
            {shown.length} of {channels.length}
          </span>
          <ChevronDown aria-hidden="true" className="text-ink-secondary" />
        </Button>
      </PopoverTrigger>
      <PopoverContent
        container={portal}
        align="start"
        aria-label="Choose channels"
        collisionPadding={8}
        // Under the stage the button is as wide as the page. Beside the list the picture stays in
        // sight, but on a phone it does not.
        className="flex max-h-(--radix-popover-content-available-height) w-(--radix-popover-trigger-width) max-w-96 min-w-72 flex-col p-0"
      >
        <Command label="Find a channel" filter={finds} className="min-h-0">
          <CommandInput
            placeholder="Find a channel"
            // Channels that are off cannot be reached with the keys, so the reason is said here.
            aria-describedby={isFull ? reasonId : undefined}
          />
          {/* As high as at first while somebody types, so that the field stays where it is. In a low
              window it is lower. */}
          <CommandList label="Channels" className="h-80 min-h-0">
            <CommandEmpty>No channel with this name</CommandEmpty>
            <CommandGroup>
              {channels.map((_, channel) => {
                const isShown = shown.includes(channel);
                const name = channelName(file, channel);
                return (
                  <CommandItem
                    key={channel}
                    // Two channels may have the same name.
                    value={String(channel)}
                    keywords={[name]}
                    aria-checked={isShown}
                    disabled={isFull && !isShown}
                    onSelect={() => session.apply(toggleChannel(channel))}
                  >
                    <span className="min-w-0 flex-1 wrap-anywhere">{name}</span>
                    {isShown ? <Check aria-hidden="true" className="size-4 shrink-0" /> : null}
                  </CommandItem>
                );
              })}
            </CommandGroup>
          </CommandList>
          {isFull ? (
            <p
              id={reasonId}
              className="shrink-0 border-t px-4 py-2 text-caption text-muted-foreground"
            >
              {MOST_CHANNELS} at most
            </p>
          ) : null}
        </Command>
      </PopoverContent>
    </Popover>
  );
}
