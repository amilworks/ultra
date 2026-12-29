/** The half of a worker's life that is the same for every worker. */

/** Answers to the page. */
export type Post<Event> = (event: Event, transfer?: Transferable[]) => void;

/** Asked by `platform.ts` from time to time, to notice a worker that hangs. */
export const PING = "ping";
/** The answer. A worker also says it before anything else: its script has arrived. */
export const PONG = "pong";

/** Receives what the page says. The types are those of a window, because this project is
 * compiled against the page's types. */
export const serve = <Command, Event>(receive: (command: Command) => void): Post<Event> => {
  self.onmessage = ({ data }: MessageEvent<Command | typeof PING>) => {
    if (data === PING) self.postMessage(PONG);
    else receive(data as Command);
  };
  self.postMessage(PONG);
  return (event, transfer = []) => self.postMessage(event, { transfer });
};

/** Every browser with this engine says this number, whatever its version. Chromium says 537. */
const isWebKit = () => navigator.userAgent.includes("AppleWebKit/605");

/** How often the timer of a worker goes off there. With 2 s between, it hears late now and then. */
const AWAKE_MS = 500;
let isAwake = false;

/**
 * Hears what another worker says.
 *
 * In WebKit, as of Safari 27, a worker without a timer that has had nothing to do for a second may
 * notice a message at a port only a second after it was sent. What the page or a server says it
 * hears at once. So it gets a timer, which does nothing.
 */
export const hear = <Message>(port: MessagePort, receive: (message: Message) => void) => {
  port.onmessage = ({ data }: MessageEvent<Message>) => receive(data);
  if (isAwake || !isWebKit()) return;
  isAwake = true;
  self.setInterval(() => undefined, AWAKE_MS);
};

export const messageOf = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);
