import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiClient, isUploadCanceled, UploadPausedError, type UploadProgressEvent } from "./api";

type Asked = { files: Array<{ file_token: string; relative_path: string; size_bytes: number }> };

/** A server that takes any folder. `canFinish` says whether it can put a store together, `stopped` as what
 * somebody ends the upload, and `arrived` what it has of the store already. `touched` are the files that
 * something was sent or asked about. */
const startServer = ({ canFinish = true, stopped = "", arrived = [] as string[] } = {}) => {
  const sessions: Array<Asked & { idempotency_key: string }> = [];
  const touched = new Set<string>();
  const session = { session_id: "session", status: "active" };
  let ended = stopped;
  const answer = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const [, token, part] = /\/files\/([^/]+)\/(chunks|complete)/.exec(String(input)) ?? [];
      if (token) touched.add(sessions[0].files.find((file) => file.file_token === token)?.relative_path ?? "");
      if (String(input).endsWith("/finalize-bundle")) {
        return canFinish
          ? answer({ bundles: [{ file_id: "file_store", original_name: "a.zarr" }] })
          : answer({ error: "The store is not complete." }, 500);
      }
      if (String(input).endsWith("/cancel")) {
        ended = "canceled";
        return answer({ session });
      }
      if (part && ended) {
        return answer({ error: `upload session is ${ended}` }, 409);
      }
      if (part === "chunks") {
        return answer({ session, chunk: { size_bytes: (init?.body as Blob).size } });
      }
      if (part === "complete") {
        return answer({ session, resource: { file_id: token } });
      }
      const asked = JSON.parse(String(init?.body));
      sessions.push(asked);
      const files = (asked as Asked).files.map((file) =>
        arrived.includes(file.relative_path)
          ? { ...file, status: "completed", resource_id: "file_store" }
          : { ...file, status: "pending" }
      );
      return answer({ session: { ...session, metadata: { bundles: { "a.zarr": {} } } }, files, chunks: [] });
    })
  );
  return { sessions, touched };
};

/** A server that knows one upload already, whose status is `known`, or none at all. */
const startServerThatKnows = (known: "active" | "canceled" | null) => {
  const sentTo: string[] = [];
  const answer = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const [, id = "new", part] = /\/upload-sessions\/([^/]+)(?:\/files\/[^/]+\/(\w+))?/.exec(String(input)) ?? [];
      const status = id === "new" ? "active" : known;
      const session = { session_id: id, status };
      if (!status) return answer({ error: "not found" }, 404);
      if (part && status === "canceled") return answer({ error: "upload session is canceled" }, 409);
      if (part === "chunks") {
        sentTo.push(id);
        return answer({ session, chunk: { size_bytes: (init?.body as Blob).size } });
      }
      if (part === "complete") return answer({ session, resource: { file_id: `file of ${id}` } });
      return answer({ session, files: [{ file_token: "token", status: "pending" }], chunks: [] });
    })
  );
  return { sentTo };
};

/** A server at the end of a slow line. Pieces are on their way for `duration`, unless they are broken off,
 * and Pause and Cancel are never answered. If `refusesFirst`, it does not take the first piece. `pieces`
 * are the files of which something was sent. */
const startSlowServer = ({ duration = Infinity, refusesFirst = false } = {}) => {
  const pieces: string[] = [];
  const session = { session_id: "session", status: "active" };
  const answer = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const [, token, part] = /\/files\/([^/]+)\/(chunks|complete)/.exec(String(input)) ?? [];
      if (/\/(pause|cancel)$/.test(String(input))) return new Promise<Response>(() => {});
      if (part === "complete") return answer({ session, resource: { file_id: token } });
      if (!part) return answer({ session, files: (JSON.parse(String(init?.body)) as Asked).files, chunks: [] });
      init?.signal?.throwIfAborted();
      pieces.push(token);
      if (refusesFirst && pieces.length === 1) return answer({ error: "chunk checksum mismatch" }, 400);
      return new Promise<Response>((resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(init.signal?.reason));
        if (duration < Infinity) {
          setTimeout(() => resolve(answer({ session, chunk: { size_bytes: 1 } })), duration);
        }
      });
    })
  );
  return { pieces };
};

const inFolder = (path: string, text: string): File => {
  const file = new File([text], path.split("/").pop() ?? "", { lastModified: 1 });
  Object.defineProperty(file, "webkitRelativePath", { value: path });
  return file;
};

describe("the upload of a store", () => {
  afterEach(() => vi.unstubAllGlobals());

  const files = [inFolder("a.zarr/zarr.json", "{}"), inFolder("a.zarr/0/c/0/0", "0123456789")];
  const upload = async (sent: File[]) => {
    const events: UploadProgressEvent[] = [];
    const client = new ApiClient({ baseUrl: "https://ultra.example.org" });
    const { uploaded } = await client
      .uploadFiles(sent, { onProgress: (event) => events.push(event) })
      .catch(() => ({ uploaded: [] }));
    return { uploaded, events };
  };

  it("is complete when the server has put it together, and not before", async () => {
    startServer();
    const { uploaded, events } = await upload(files);
    expect(uploaded.map(({ file_id }) => file_id)).toEqual(["file_store"]);
    expect(new Set(events.map(({ fileName }) => fileName))).toEqual(new Set(["a.zarr"]));
    expect(events.slice(-2).map(({ status }) => status)).toEqual(["verifying", "completed"]);

    startServer({ canFinish: false });
    const failed = await upload(files);
    expect(failed.events.slice(-2).map(({ status }) => status)).toEqual(["verifying", "failed"]);
  });

  it("tells an upload that somebody has paused or canceled from one that has failed", async () => {
    const client = new ApiClient({ baseUrl: "https://ultra.example.org" });
    startServer({ stopped: "canceled" });
    expect(await client.uploadFiles(files).catch(isUploadCanceled)).toBe(true);
    startServer({ canFinish: false });
    expect(await client.uploadFiles(files).catch(isUploadCanceled)).toBe(false);

    // A piece can still be on its way when somebody presses Pause.
    startServer({ stopped: "paused" });
    expect((await upload(files)).events.slice(-1).map(({ status }) => status)).toEqual(["paused"]);
  });

  it("ends if somebody canceled it before the server knew of it", async () => {
    startServer();
    const client = new ApiClient({ baseUrl: "https://ultra.example.org" });
    const upload = client.uploadFiles(files, { isCanceled: () => true });
    await expect(upload).rejects.toSatisfy(isUploadCanceled);
  });

  it("goes on where it stopped, in whatever order the folder lists its files", async () => {
    const { sessions } = startServer();
    await upload(files);
    await upload([...files].reverse());
    expect(sessions[0].files.map((file) => file.relative_path)).toEqual(["a.zarr/0/c/0/0", "a.zarr/zarr.json"]);
    expect(sessions[1]).toEqual(sessions[0]);
  });

  it("is the same one whatever goes up with it", async () => {
    const { sessions } = startServer();
    await upload(files);
    const together = [new File([], "notes.txt"), inFolder("b.zarr/zarr.json", "{}"), ...files];
    const { uploaded } = await upload(together);
    expect(sessions.slice(1)).toContainEqual(sessions[0]);
    // The answer has both stores and the file beside them.
    expect(uploaded).toHaveLength(3);
  });

  it("leaves out what has arrived already", async () => {
    const { touched } = startServer({ arrived: ["a.zarr/0/c/0/0"] });
    const { uploaded, events } = await upload(files);
    expect([...touched]).toEqual(["a.zarr/zarr.json"]);
    expect(uploaded.map(({ file_id }) => file_id)).toEqual(["file_store"]);
    // Ten of twelve bytes are there from the beginning.
    expect(events.map(({ status, bytesVerified }) => [status, bytesVerified])).toEqual([
      ["creating", 0],
      ["uploading", 10],
      ["uploading", 12],
      ["verifying", 12],
      ["completed", 12],
    ]);

    // Everything was there, but its end did not come.
    const { touched: none } = startServer({ arrived: files.map((file) => file.webkitRelativePath) });
    expect((await upload(files)).uploaded.map(({ file_id }) => file_id)).toEqual(["file_store"]);
    expect([...none]).toEqual([]);
  });
});

describe("a file that goes on after a stop", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("goes on with its upload, or begins again if that is gone or was canceled", async () => {
    const goOn = async (known: "active" | "canceled" | null) => {
      const { sentTo } = startServerThatKnows(known);
      const { uploaded } = await new ApiClient({ baseUrl: "https://ultra.example.org" }).uploadFiles(
        [new File(["0123456789"], "scan.tif")],
        { resumeSession: { sessionId: "old", fileToken: "token", progressId: "line" } }
      );
      return { sentTo, became: uploaded.map(({ file_id }) => file_id) };
    };
    expect(await goOn("active")).toEqual({ sentTo: ["old"], became: ["file of old"] });
    expect(await goOn("canceled")).toEqual({ sentTo: ["new"], became: ["file of new"] });
    expect(await goOn(null)).toEqual({ sentTo: ["new"], became: ["file of new"] });
  });
});

describe("files that are chosen together", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("name the upload that they share as soon as there is one, and also when it ends", async () => {
    const files = Array.from("abcdef", (name) => new File([name], name, { lastModified: 1 }));
    const said = async (stopped: string) => {
      startServer({ stopped });
      const events: UploadProgressEvent[] = [];
      const client = new ApiClient({ baseUrl: "https://ultra.example.org" });
      await client.uploadFiles(files, { onProgress: (event) => events.push(event) }).catch(() => null);
      return files.map(({ name }) =>
        [
          ...new Set(
            events
              .filter((event) => event.fileName === name)
              .map(({ status, sessionId }) => `${status} ${sessionId}`)
          ),
        ]
      );
    };
    const until = (end: string) => (_: File, index: number) => [
      "creating undefined",
      "queued session",
      // Four go up at a time. The other two never begin.
      ...(index < 4 ? ["uploading session"] : []),
      `${end} session`,
    ];
    expect(await said("canceled")).toEqual(files.map(until("failed")));
    expect(await said("paused")).toEqual(files.map(until("paused")));
  });
});

describe("an upload that ends early", () => {
  afterEach(() => vi.unstubAllGlobals());

  const store = Array.from("abcdef", (name) => inFolder(`a.zarr/${name}`, name));
  const start = (files: File[], line = {}) => {
    const { pieces } = startSlowServer(line);
    const client = new ApiClient({ baseUrl: "https://ultra.example.org" });
    const said: string[] = [];
    const upload = client.uploadFiles(files, { onProgress: ({ status }) => said.push(status) });
    return { client, pieces, said, upload };
  };
  const settled = () => new Promise((done) => setTimeout(done, 50));

  it.each([
    ["a file", [new File(["a"], "a.tif")], 1],
    ["a store", store, 4],
  ])("breaks off what is on its way when %s is paused or canceled", async (_, files, atOnce) => {
    const canceled = start(files);
    await vi.waitFor(() => expect(canceled.pieces).toHaveLength(atOnce));
    // Until a line says this, it has no buttons for it.
    expect(canceled.said.slice(-1)).toEqual(["uploading"]);
    void canceled.client.cancelUploadSession("session");
    await expect(canceled.upload).rejects.toSatisfy(isUploadCanceled);

    const paused = start(files);
    await vi.waitFor(() => expect(paused.pieces).toHaveLength(atOnce));
    void paused.client.pauseUploadSession("session");
    await expect(paused.upload).rejects.toBeInstanceOf(UploadPausedError);
    expect(paused.said.slice(-1)).toEqual(["paused"]);

    await settled();
    expect([canceled.pieces.length, paused.pieces.length]).toEqual([atOnce, atOnce]);
  });

  it("sends nothing more of a store when a file of it has failed", async () => {
    const { pieces, said, upload } = start(store, { duration: 5, refusesFirst: true });
    await expect(upload).rejects.toThrow("Request failed with status 400");
    expect(said.slice(-1)).toEqual(["failed"]);
    const sent = pieces.length;
    await settled();
    expect(pieces).toHaveLength(sent);
  });
});
