const $ = (id) => document.getElementById(id);
const form = $("form"), slip = $("slip"), go = $("go");
const numeric = ["person_age", "person_income", "person_emp_length", "loan_amnt", "loan_int_rate", "cb_person_cred_hist_length"];

const samples = {
  safe: { person_age: 34, person_income: 90000, person_emp_length: 9, person_home_ownership: "MORTGAGE", loan_amnt: 6000, loan_int_rate: 7.5, loan_intent: "HOMEIMPROVEMENT", loan_grade: "A", cb_person_cred_hist_length: 10, cb_person_default_on_file: "N" },
  risky: { person_age: 23, person_income: 28000, person_emp_length: 1, person_home_ownership: "RENT", loan_amnt: 14000, loan_int_rate: 16.8, loan_intent: "DEBTCONSOLIDATION", loan_grade: "E", cb_person_cred_hist_length: 2, cb_person_default_on_file: "Y" },
};

const ratio = () => {
  const income = Number(form.person_income.value), amount = Number(form.loan_amnt.value);
  return income > 0 && amount > 0 ? amount / income : 0;
};
const showRatio = () => { $("ratio").textContent = ratio() ? Math.round(ratio() * 100) + "%" : "–"; };

let version = 0; // bumps on every edit, so stale replies are ignored
function reset(message = "Fill in the form, then select Check risk.") {
  version++;
  slip.className = "";
  $("score").textContent = "–";
  $("fill").style.transform = "scaleX(0)";
  $("cut").hidden = true;
  $("stamp").replaceChildren();
  $("note").textContent = message;
}

form.addEventListener("input", () => { showRatio(); reset(); });

document.querySelectorAll("[data-sample]").forEach((button) => {
  button.addEventListener("click", () => {
    Object.entries(samples[button.dataset.sample]).forEach(([k, v]) => { form.elements[k].value = v; });
    showRatio();
    reset("Sample filled. Select Check risk.");
  });
});

function countUp(target, run) {
  const start = performance.now();
  (function frame(now) {
    if (run !== version) return;
    const t = Math.min(Math.max((now - start) / 1000, 0), 1);
    $("score").textContent = (target * (1 - (1 - t) ** 3)).toFixed(1);
    if (t < 1) requestAnimationFrame(frame);
  })(start);
}

function show(result, run) {
  const p = result.default_probability * 100, cut = result.threshold * 100;
  const risky = result.default_prediction === 1;
  slip.className = risky ? "risky" : "safe";
  countUp(p, run);
  $("fill").style.transform = `scaleX(${p / 100})`;
  $("cut").hidden = false;
  $("cut").style.left = cut + "%";
  $("cut").firstElementChild.textContent = "cut-off " + cut.toFixed(0) + "%";
  const stamp = document.createElement("b");
  stamp.textContent = result.Result;
  $("stamp").replaceChildren(stamp);
  $("note").textContent = risky
    ? "The estimate is at or above the model’s cut-off."
    : "The estimate is below the model’s cut-off.";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = Object.fromEntries(new FormData(form));
  numeric.forEach((k) => { body[k] = Number(body[k]); });
  body.loan_percent_income = Number(ratio().toFixed(2));

  reset("Checking. The first request can take a while if the server was asleep.");
  const run = version;
  go.disabled = true;
  go.textContent = "Checking…";
  if (window.innerWidth <= 800) slip.scrollIntoView({ behavior: "smooth" });

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new Error(response.status === 422 ? "Check the values you entered." : `Server error ${response.status}. Check the Render logs.`);
    const result = await response.json();
    if (run === version) show(result, run);
  } catch (error) {
    if (run === version) {
      reset(error instanceof TypeError ? "Couldn’t reach the server. Try again." : error.message);
      slip.classList.add("shake");
    }
  } finally {
    go.disabled = false;
    go.textContent = "Check risk";
  }
});
