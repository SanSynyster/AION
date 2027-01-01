import rawFixture from "../fixtures/studio-fixture.json";

export type Fixture = typeof rawFixture;
export const fixture = rawFixture as Fixture;
export type View = "overview" | "retrieval" | "research" | "evidence" | "results";

export const navigation: { id: View; label: string; number: string }[] = [
  { id: "overview", label: "Overview", number: "01" },
  { id: "retrieval", label: "Retrieval explorer", number: "02" },
  { id: "research", label: "Research execution", number: "03" },
  { id: "evidence", label: "Evidence & context", number: "04" },
  { id: "results", label: "Scientific results", number: "05" },
];
