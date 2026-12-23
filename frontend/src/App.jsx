
import { useState, useEffect } from "react";
import "./App.css";

function App() {
  const API = "http://127.0.0.1:5000";

  const [customer, setCustomer] = useState({
    recency_days: 30,
    tenure_days: 365,
    visits_30d: 5,
    spend_30d: 1500,
    avg_basket_value: 300,
    top_category: "DAIRY",
    preferred_time_of_day: "afternoon",
    age_band: "Unknown",
    income_band: "Unknown",
    household_size: "Unknown"
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [customers, setCustomers] = useState([]);
  const [search, setSearch] = useState("");
  const [selectedCustomer, setSelectedCustomer] = useState("");
  const [customerResult, setCustomerResult] = useState(null);
  const [customerLoading, setCustomerLoading] = useState(false);
  const [customerError, setCustomerError] = useState("");

  useEffect(() => {
    const loadCustomers = async () => {
      try {
        setCustomerError("");

        const response = await fetch(
          `${API}/customers?search=${encodeURIComponent(search)}`
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(data.error || "Unable to load customers");
        }

        setCustomers(data.customers || []);
      } catch (err) {
        setCustomerError(err.message);
      }
    };

    loadCustomers();
  }, [search]);

  const handleChange = (e) => {
    setCustomer({
      ...customer,
      [e.target.name]: e.target.value
    });
  };

  const predictChurn = async (e) => {
    e.preventDefault();

    setLoading(true);
    setResult(null);
    setError("");

    try {
      const response = await fetch(`${API}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          ...customer,
          recency_days: Number(customer.recency_days),
          tenure_days: Number(customer.tenure_days),
          visits_30d: Number(customer.visits_30d),
          spend_30d: Number(customer.spend_30d),
          avg_basket_value: Number(customer.avg_basket_value)
        })
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Prediction failed");
      }

      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const predictSelectedCustomer = async () => {
    if (!selectedCustomer) {
      setCustomerError("Please select a customer first.");
      return;
    }

    setCustomerLoading(true);
    setCustomerResult(null);
    setCustomerError("");

    try {
      const response = await fetch(
        `${API}/customer/${selectedCustomer}/predict`
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Prediction failed");
      }

      setCustomerResult(data);
    } catch (err) {
      setCustomerError(err.message);
    } finally {
      setCustomerLoading(false);
    }
  };

  const getRiskClass = (risk) => {
    if (risk === "High") return "high";
    if (risk === "Medium") return "medium";
    return "low";
  };

  const PredictionResult = ({ data, title }) => (
    <div className={`prediction-result ${getRiskClass(data.risk_level)}`}>
      <div className="result-heading">
        <div>
          <span className="section-tag">AI ANALYSIS COMPLETE</span>
          <h2>{title}</h2>
        </div>

        <span className={`risk-badge ${getRiskClass(data.risk_level)}`}>
          {data.risk_level} Risk
        </span>
      </div>

      <div className="result-metrics">
        <div className="probability-box">
          <p>Churn Probability</p>
          <h1>{data.churn_probability}%</h1>

          <div className="progress-track">
            <div
              className={`progress-fill ${getRiskClass(data.risk_level)}`}
              style={{
                width: `${Math.min(
                  100,
                  Math.max(0, Number(data.churn_probability))
                )}%`
              }}
            />
          </div>

          <small>Estimated likelihood of customer churn</small>
        </div>

        <div className="status-box">
          <p>Prediction Status</p>

          <h2>
            {data.prediction === 1 ? "At Risk" : "Retained"}
          </h2>

          <span className={`status-pill ${getRiskClass(data.risk_level)}`}>
            {data.message}
          </span>
        </div>
      </div>

      <div className="offer-box">
        <div className="offer-icon">âœ¦</div>

        <div>
          <span className="section-tag">SMART RETENTION STRATEGY</span>
          <h3>Recommended Offer</h3>
          <p>{data.recommended_offer}</p>
        </div>
      </div>
    </div>
  );

  return (
    <div className="dashboard">
      <header className="header">
        <div className="brand-icon">CA</div>

        <div>
          <h1>Customer Churn Prediction</h1>
          <p>AI Powered Supermarket Customer Analytics</p>
        </div>

        <div className="live-status">
          <span className="live-dot" />
          AI MODEL ACTIVE
        </div>
      </header>

      <main className="dashboard-main">
        <div className="welcome">
          <div>
            <span className="section-tag">CUSTOMER INTELLIGENCE</span>
            <h2>Analytics Dashboard</h2>
            <p>
              Understand customer behavior and identify churn risks
              with machine learning.
            </p>
          </div>

          <div className="model-chip">
            <span>âœ¦</span> XGBoost
          </div>
        </div>

        <div className="cards">
          <div className="card">
            <div className="stat-icon blue">â™™</div>
            <p>Total Customers</p>
            <h1>12,473</h1>
            <small>Dataset records</small>
          </div>

          <div className="card">
            <div className="stat-icon green">âœ“</div>
            <p>Model Accuracy</p>
            <h1>85.81%</h1>
            <small>Classification accuracy</small>
          </div>

          <div className="card">
            <div className="stat-icon purple">âŒ</div>
            <p>ROC-AUC Score</p>
            <h1>0.8911</h1>
            <small>Model discrimination</small>
          </div>

          <div className="card">
            <div className="stat-icon orange">âœ¦</div>
            <p>Algorithm</p>
            <h1 className="algorithm">XGBoost</h1>
            <small>Ensemble machine learning</small>
          </div>
        </div>

        <section className="content">
          <div className="section-heading">
            <div>
              <span className="section-tag">DATASET ANALYSIS</span>
              <h2>Real Customer Churn Analysis</h2>
              <p>
                Search your customer database and analyze
                individual customer retention risk.
              </p>
            </div>

            <div className="section-icon">âŒ•</div>
          </div>

          <div className="customer-search">
            <label>
              Search Customer ID
              <input
                type="text"
                placeholder="Enter customer ID, e.g. 1"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setSelectedCustomer("");
                  setCustomerResult(null);
                }}
              />
            </label>

            <label>
              Select Customer
              <select
                value={selectedCustomer}
                onChange={(e) => {
                  setSelectedCustomer(e.target.value);
                  setCustomerResult(null);
                  setCustomerError("");
                }}
              >
                <option value="">-- Select Customer --</option>

                {customers.map((c) => (
                  <option
                    key={c.customer_id}
                    value={c.customer_id}
                  >
                    Customer {c.customer_id} | Recency: {c.recency_days} days
                    | Visits: {c.visits_30d}
                    | Spend: â‚¹{Number(c.spend_30d).toFixed(2)}
                  </option>
                ))}
              </select>
            </label>

            <button
              className="primary-button"
              type="button"
              onClick={predictSelectedCustomer}
              disabled={customerLoading || !selectedCustomer}
            >
              {customerLoading
                ? "Analyzing Customer..."
                : "âœ¦ Predict Selected Customer"}
            </button>
          </div>

          {customerError && (
            <p className="error">{customerError}</p>
          )}

          {customerResult && (
            <PredictionResult
              data={customerResult}
              title={`Customer ${customerResult.customer_id} Analysis`}
            />
          )}
        </section>

        <section className="content">
          <div className="section-heading">
            <div>
              <span className="section-tag">CUSTOM INPUT ANALYSIS</span>
              <h2>Predict Customer Churn</h2>
              <p>
                Enter customer behavior and purchase details
                to generate an AI churn prediction.
              </p>
            </div>

            <div className="section-icon">âœ¦</div>
          </div>

          <form onSubmit={predictChurn}>
            <div className="form-grid">
              <label>
                Recency (Days)
                <input
                  name="recency_days"
                  type="number"
                  min="0"
                  value={customer.recency_days}
                  onChange={handleChange}
                  required
                />
              </label>

              <label>
                Customer Tenure (Days)
                <input
                  name="tenure_days"
                  type="number"
                  min="0"
                  value={customer.tenure_days}
                  onChange={handleChange}
                  required
                />
              </label>

              <label>
                Visits in 30 Days
                <input
                  name="visits_30d"
                  type="number"
                  min="0"
                  value={customer.visits_30d}
                  onChange={handleChange}
                  required
                />
              </label>

              <label>
                Spending in 30 Days (â‚¹)
                <input
                  name="spend_30d"
                  type="number"
                  min="0"
                  step="0.01"
                  value={customer.spend_30d}
                  onChange={handleChange}
                  required
                />
              </label>

              <label>
                Average Basket Value (â‚¹)
                <input
                  name="avg_basket_value"
                  type="number"
                  min="0"
                  step="0.01"
                  value={customer.avg_basket_value}
                  onChange={handleChange}
                  required
                />
              </label>

              <label>
                Top Category
                <select
                  name="top_category"
                  value={customer.top_category}
                  onChange={handleChange}
                >
                  <option>DAIRY</option>
                  <option>FRESH FOOD</option>
                  <option>BAKERY</option>
                  <option>DELI MEATS</option>
                  <option>SOFT DRINKS</option>
                  <option>FROZEN PIZZA</option>
                  <option>CIGARETTES</option>
                </select>
              </label>

              <label>
                Preferred Time
                <select
                  name="preferred_time_of_day"
                  value={customer.preferred_time_of_day}
                  onChange={handleChange}
                >
                  <option>morning</option>
                  <option>afternoon</option>
                  <option>evening</option>
                </select>
              </label>
            </div>

            <button
              className="primary-button"
              type="submit"
              disabled={loading}
            >
              {loading ? "Analyzing Data..." : "âœ¦ Predict Churn"}
            </button>
          </form>

          {error && <p className="error">{error}</p>}

          {result && (
            <PredictionResult
              data={result}
              title="Manual Customer Analysis"
            />
          )}
        </section>

        <footer>
          <p>Customer Churn Prediction Â· AI Analytics Dashboard</p>
          <span>Powered by XGBoost Machine Learning</span>
        </footer>
      </main>
    </div>
  );
}

export default App;

