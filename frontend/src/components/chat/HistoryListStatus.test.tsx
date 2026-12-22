import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { HistoryListStatus } from "./HistoryListStatus";

describe("HistoryListStatus", () => {
  it("calls an account empty only once its chats have been read", () => {
    const { rerender } = render(<HistoryListStatus state="loading" />);
    expect(screen.getByText("Loading chats…")).toBeInTheDocument();
    expect(screen.queryByText("No chats yet")).not.toBeInTheDocument();

    rerender(<HistoryListStatus state="failed" />);
    expect(screen.getByRole("status")).toHaveTextContent("Couldn’t load your chats");
    expect(screen.getByRole("button", { name: "Reload" })).toBeEnabled();
    expect(screen.queryByText("No chats yet")).not.toBeInTheDocument();

    rerender(<HistoryListStatus state="ready" />);
    expect(screen.getByText("No chats yet")).toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });
});
