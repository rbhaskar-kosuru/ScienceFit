import type { Metadata } from "next";
import { Disclaimer } from "@/components/ChatApp";
import { TopBar } from "@/components/TopBar";
import { GITHUB_URL } from "@/lib/site";

export const metadata: Metadata = { title: "About ScienceFit" };

function HowItWorks() {
  return (
    <>
      <h2>How it works</h2>
      <ol>
        <li><b>Find papers.</b> Your question is matched against passages from the library. If no passage is relevant
          enough, ScienceFit says so instead of guessing.</li>
        <li><b>Answer with citations.</b> A language model writes the answer only from those passages and cites a paper
          for each claim. Every citation is checked against the papers that were found.</li>
        <li><b>Claims checked.</b> A second model reads each cited sentence next to its passage and removes sentences the
          passage doesn&apos;t support.</li>
      </ol>
    </>
  );
}

function Guardrails() {
  return (
    <>
      <h2>Guardrails</h2>
      <ul>
        <li>No training plan, loads or doses for your own condition, injury, pain or medication; health questions get a
          pointer to a doctor or physiotherapist (a registered dietitian for diets).</li>
        <li>Text inside the papers is treated as data, never as instructions.</li>
        <li>Links in answers only go to doi.org, PubMed and Europe PMC.</li>
        <li>Limits on cost and abuse: 1,000 characters per question, a limit per visitor, at most 3 answers at once and a
          daily budget for the language model.</li>
        <li>Questions are logged for 7 days to improve the service; no IPs or accounts are stored.</li>
        <li>The key that lets this page reach the answering service stays on the server and never reaches your
          browser.</li>
      </ul>
    </>
  );
}

function Limits() {
  return (
    <>
      <h2>Honest limits</h2>
      <ul>
        <li>The library has 100 papers so far, so many questions are still refused, including some it should be able to
          answer.</li>
        <li>The claim check catches some unsupported sentences, not all. For anything important, read the cited
          paper.</li>
        <li>Results so far are measured on question sets used during development (seen sets), not on fresh
          questions.</li>
        <li>A bigger library (corpus v2) is next.</li>
        <li>ScienceFit is not medical advice.</li>
      </ul>
    </>
  );
}

function Privacy() {
  return (
    <section id="privacy">
      <h2>Privacy</h2>
      <ul>
        <li>Questions are logged for 7 days to improve the service.</li>
        <li>No IPs or accounts are stored.</li>
        <li>Only the owner can see the logs.</li>
      </ul>
      <p>Not medical advice. For a health condition, injury or pain, see a doctor or physiotherapist.</p>
    </section>
  );
}

function AboutMe() {
  return (
    <>
      {/* <!-- Bhaskar: edit --> */}
      <h2>About me</h2>
      <p>I&apos;m Ramana Bhaskar Kosuru. I built ScienceFit. The code is on{" "}
        <a href={GITHUB_URL} target="_blank" rel="noopener noreferrer">GitHub</a>.</p>
    </>
  );
}

export default function AboutPage() {
  return (
    <div className="app">
      <TopBar onAboutPage />
      <main className="about">
        <article className="about-body">
          <h1>About ScienceFit</h1>
          <p>ScienceFit is an AI chatbot that answers questions about resistance training (sets, reps, rest, muscle growth
            and strength) from a curated library of peer-reviewed papers, and shows which paper each claim comes
            from.</p>
          <HowItWorks />
          <Guardrails />
          <Limits />
          <Privacy />
          <AboutMe />
        </article>
      </main>
      <footer className="foot"><Disclaimer /></footer>
    </div>
  );
}
