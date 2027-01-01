import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import App from "../src/studio/App";
import { fixture } from "../src/studio/types";

describe("AION Research Studio static replay", () => {
  it("navigates between the overview and separately labeled verified results", () => {
    render(<App />);
    expect(
      screen.getByRole("heading", { name: /research, with the evidence trail/i }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Scientific results" }));
    expect(screen.getByText("VERIFIED ANALYSIS")).toBeInTheDocument();
    expect(screen.getByText(/not outputs from the synthetic replay/i)).toBeInTheDocument();
    expect(screen.getByText("−42.50")).toBeInTheDocument();
    expect(
      screen.getByText(/complete six-contrast protocol remains unfinished/i),
    ).toBeInTheDocument();
  });

  it("switches retrieval profiles and keeps score semantics visible", () => {
    render(<App />);
    fireEvent.click(
      within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("button", {
        name: "Retrieval explorer",
      }),
    );
    expect(screen.getByRole("heading", { name: "Dense" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /Hybrid RRF/ }));
    expect(screen.getByRole("heading", { name: "Hybrid RRF" })).toBeInTheDocument();
    expect(screen.getByText(/scores belong to their own retrieval path/i)).toBeInTheDocument();
    expect(screen.getAllByText(/fused rank score, not a probability/i).length).toBeGreaterThan(0);
  });

  it("switches through every retrieval profile while exposing long score semantics", () => {
    render(<App />);
    fireEvent.click(
      within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("button", {
        name: "Retrieval explorer",
      }),
    );
    const longScoreType = "cosine_equivalent_normalized_dot_product_higher_is_better_v1";
    for (const label of ["Dense", "Lexical", "Hybrid RRF", "Dense + fixture reranker"]) {
      const tabs = screen.getAllByRole("tab");
      const tab =
        tabs.find((item) => item.textContent?.trim() === label) ??
        tabs.find((item) => item.textContent?.trim().startsWith(label));
      if (!tab) throw new Error(`Missing retrieval tab: ${label}`);
      fireEvent.click(tab);
      expect(screen.getByRole("heading", { name: label })).toBeInTheDocument();
      if (label === "Dense") {
        expect(screen.getAllByText(longScoreType).length).toBeGreaterThan(0);
      }
      if (label === "Dense + fixture reranker") {
        expect(screen.getAllByText("raw_scalar_logit_v1").length).toBeGreaterThan(0);
      }
    }
  });

  it("replays and resets production-path research steps", () => {
    render(<App />);
    fireEvent.click(
      within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("button", {
        name: "Research execution",
      }),
    );
    expect(screen.getByRole("heading", { name: "Request" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Step 6: Synthesis admission" }));
    expect(screen.getByRole("heading", { name: "Synthesis admission" })).toBeInTheDocument();
    expect(screen.getByText(/serialized characters/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "↺ Reset replay" }));
    expect(screen.getByRole("heading", { name: "Request" })).toBeInTheDocument();
  });

  it("opens the selected candidate identity and exposes its evidence lifecycle", () => {
    render(<App />);
    fireEvent.click(
      within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("button", {
        name: "Evidence & context",
      }),
    );
    const firstSelected = fixture.retrieval_profiles
      .find((profile) => profile.id === "dense")
      ?.candidates.find((candidate) => candidate.selection_status === "selected");
    if (!firstSelected) throw new Error("The fixture must include a selected dense candidate");
    fireEvent.change(screen.getByLabelText("Fixture profile"), { target: { value: "dense" } });
    const candidateButton = screen.getByRole("button", {
      name: new RegExp(firstSelected.identity.slice(0, 20)),
    });
    fireEvent.click(candidateButton);
    expect(screen.getByRole("heading", { name: firstSelected.source_title })).toBeInTheDocument();
    expect(screen.getByText(firstSelected.identity)).toBeInTheDocument();
    expect(screen.getByText("Candidate rank")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /serialized characters/i })).toBeInTheDocument();
  });

  it("links a registered evidence record back to its source in the explorer", () => {
    render(<App />);
    fireEvent.click(
      within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("button", {
        name: "Research execution",
      }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Step 5: Evidence registration" }));
    const evidenceLink = screen.getByRole("button", {
      name: new RegExp(fixture.ordinary_research.registered_evidence[0].evidence_id.slice(0, 15)),
    });
    fireEvent.click(evidenceLink);
    expect(screen.getByText("CANONICAL PASSAGE RECORD")).toBeInTheDocument();
    expect(
      screen.getAllByText(fixture.ordinary_research.registered_evidence[0].source_title ?? "")
        .length,
    ).toBeGreaterThan(0);
    expect(screen.getByText(/Supplied to scripted synthesis adapter · E\d/)).toBeInTheDocument();
  });
});
