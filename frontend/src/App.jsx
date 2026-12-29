
import { useState, useEffect } from "react";
import {
  Users,
  ShieldAlert,
  ShieldCheck,
  Activity,
  BrainCircuit,
  RefreshCw,
  TrendingUp,
  Target,
  Gift,
  AlertTriangle,
  Clock,
  IndianRupee,
  Search,
  ChevronDown,
  BarChart3,
  CircleCheck,
  LoaderCircle,
  ArrowUpRight,
  Database
} from "lucide-react";

import "./App.css";

const API = "http://127.0.0.1:5000/overview";

function App() {
  const [overview, setOverview] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("All");

  const fetchOverview = async () => {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(API);
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Unable to load overview");
      }

      setOverview(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchOverview();
  }, []);

  const kpis = overview?.kpis || {};
  const bands = overview?.risk_bands || {};

  const priorityCustomers = overview?.priority_customers || [];

  const filteredCustomers = priorityCustomers.filter((customer) => {
    const matchesSearch = String(customer.customer_id)
      .toLowerCase()
      .includes(search.toLowerCase());

    const matchesRisk =
      riskFilter === "All" || customer.risk_level === riskFilter;

    return matchesSearch && matchesRisk;
  });

  const totalRiskCustomers =
    Number(bands.High || 0) +
    Number(bands.Medium || 0) +
    Number(bands.Low || 0);

  const getRiskClass = (risk) => {
    if (risk === "High") return "high";
    if (risk === "Medium") return "medium";
    return "low";
  };

  const formatCurrency = (value) => {
    return Number(value || 0).toLocaleString("en-IN", {
      style: "currency",
      currency: "INR",
      maximumFractionDigits: 2
    });
  };

  const formatNumber = (value) => {
    return Number(value || 0).toLocaleString("en-IN");
  };

  const riskPercentage = (value) => {
    if (!totalRiskCustomers) return 0;
    return (Number(value || 0) / totalRiskCustomers) * 100;
  };

  if (loading) {
    return (
      <div className="loading-screen">
        <LoaderCircle size={35} className="spin" />
        <h2>Loading Churn Overview</h2>
        <p>Fetching customer analytics from backend...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="error-screen">
        <AlertTriangle size={40} />
        <h2>Unable to Load Dashboard</h2>
        <p>{error}</p>
        <button className="primary-button" onClick={fetchOverview}>
          <RefreshCw size={18} />
          Retry
        </button>
      </div>
    );
  }

  return (
    <div className="dashboard">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="brand-logo">
            <BrainCircuit size={25} />
          </div>

          <div>
            <h2>ChurnIQ</h2>
            <span>Customer Intelligence</span>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <div className="nav-item active">
          <BarChart3 size={19} />
          <span>Churn Overview</span>
        </div>

        <div className="nav-item">
          <Users size={19} />
          <span>Customer Analytics</span>
        </div>

        <div className="nav-item">
          <Target size={19} />
          <span>Retention Strategy</span>
        </div>

        <div className="sidebar-bottom">
          <div className="model-status">
            <span className="live-dot" />
            <div>
              <strong>ML Model Active</strong>
              <small>XGBoost Engine</small>
            </div>
          </div>

          <div className="sidebar-footer">
            AI Customer Analytics
          </div>
        </div>
      </aside>

      <main className="dashboard-main">
        <header className="topbar">
          <div>
            <span className="breadcrumb">Analytics / Overview</span>
            <h1>Customer Churn Overview</h1>
          </div>

          <button className="refresh-button" onClick={fetchOverview}>
            <RefreshCw size={17} />
            Refresh Data
          </button>
        </header>

        <section className="welcome-banner">
          <div>
            <span className="banner-tag">
              <Activity size={15} />
              CUSTOMER INTELLIGENCE
            </span>

            <h2>Customer Retention Analytics</h2>

            <p>
              Monitor churn probability, identify at-risk customers
              and prioritize retention opportunities using AI.
            </p>
          </div>

          <div className="banner-art">
            <BrainCircuit size={76} strokeWidth={1.3} />
            <div className="art-orbit orbit-one" />
            <div className="art-orbit orbit-two" />
          </div>
        </section>

        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-top">
              <div className="kpi-icon blue">
                <Users size={22} />
              </div>
              <span className="kpi-label">Customers Scored</span>
            </div>

            <h2>{formatNumber(kpis.customers_scored)}</h2>

            <div className="kpi-bottom">
              <Database size={14} />
              <span>AI analyzed customers</span>
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">
              <div className="kpi-icon red">
                <ShieldAlert size={22} />
              </div>
              <span className="kpi-label">High Risk Customers</span>
            </div>

            <h2>{formatNumber(kpis.high_risk_customers)}</h2>

            <div className="kpi-bottom">
              <AlertTriangle size={14} />
              <span>Require retention attention</span>
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">
              <div className="kpi-icon purple">
                <TrendingUp size={22} />
              </div>
              <span className="kpi-label">Average Churn Risk</span>
            </div>

            <h2>{Number(kpis.average_churn_risk || 0).toFixed(2)}%</h2>

            <div className="kpi-bottom">
              <Activity size={14} />
              <span>Overall customer risk</span>
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">
              <div className="kpi-icon green">
                <Gift size={22} />
              </div>
              <span className="kpi-label">Historical Offers Received</span>
            </div>

            <h2>{formatNumber(kpis.historical_offers_received)}</h2>

            <div className="kpi-bottom">
              <CircleCheck size={14} />
              <span>Retention offer tracking</span>
            </div>
          </div>
        </section>

        <section className="analytics-grid">
          <div className="panel risk-panel">
            <div className="panel-heading">
              <div>
                <span className="panel-eyebrow">CUSTOMER SEGMENTATION</span>
                <h2>Churn Risk Distribution</h2>
                <p>Customer classification by predicted risk</p>
              </div>

              <div className="panel-icon">
                <BarChart3 size={21} />
              </div>
            </div>

            <div className="risk-total">
              <div>
                <h1>{formatNumber(totalRiskCustomers)}</h1>
                <span>Customers by risk category</span>
              </div>

              <div className="risk-total-icon">
                <Users size={23} />
              </div>
            </div>

            <div className="risk-chart">
              <div className="risk-bar">
                <div className="bar-label">
                  <span>
                    <i className="dot high-dot" />
                    High Risk
                  </span>
                  <strong>{formatNumber(bands.High)}</strong>
                </div>

                <div className="bar-track">
                  <div
                    className="bar-fill high-fill"
                    style={{
                      width: `${riskPercentage(bands.High)}%`
                    }}
                  />
                </div>

                <small>{riskPercentage(bands.High).toFixed(1)}% of scored customers</small>
              </div>

              <div className="risk-bar">
                <div className="bar-label">
                  <span>
                    <i className="dot medium-dot" />
                    Medium Risk
                  </span>
                  <strong>{formatNumber(bands.Medium)}</strong>
                </div>

                <div className="bar-track">
                  <div
                    className="bar-fill medium-fill"
                    style={{
                      width: `${riskPercentage(bands.Medium)}%`
                    }}
                  />
                </div>

                <small>{riskPercentage(bands.Medium).toFixed(1)}% of scored customers</small>
              </div>

              <div className="risk-bar">
                <div className="bar-label">
                  <span>
                    <i className="dot low-dot" />
                    Low Risk
                  </span>
                  <strong>{formatNumber(bands.Low)}</strong>
                </div>

                <div className="bar-track">
                  <div
                    className="bar-fill low-fill"
                    style={{
                      width: `${riskPercentage(bands.Low)}%`
                    }}
                  />
                </div>

                <small>{riskPercentage(bands.Low).toFixed(1)}% of scored customers</small>
              </div>
            </div>

            <div className="chart-note">
              <ShieldCheck size={17} />
              Risk categories are based on model predictions.
            </div>
          </div>

          <div className="panel reasons-panel">
            <div className="panel-heading">
              <div>
                <span className="panel-eyebrow">BEHAVIORAL INSIGHTS</span>
                <h2>Top Churn Reasons</h2>
                <p>Customer behaviors associated with churn</p>
              </div>

              <div className="panel-icon orange">
                <AlertTriangle size={21} />
              </div>
            </div>

            <div className="reason-content">
              {(overview.top_churn_reasons || []).map((reason, index) => (
                <div className="reason-card" key={index}>
                  <div className="reason-icon">
                    <Clock size={23} />
                  </div>

                  <div className="reason-info">
                    <span>Behavioral Indicator {index + 1}</span>
                    <h3>{reason.reason}</h3>
                    <p>
                      Average Value: {formatCurrency(reason.average_value)}
                    </p>
                  </div>

                  <ArrowUpRight size={18} className="reason-arrow" />
                </div>
              ))}

              {(!overview.top_churn_reasons ||
                overview.top_churn_reasons.length === 0) && (
                <div className="empty-state">
                  <Activity size={30} />
                  <p>No churn reasons available.</p>
                </div>
              )}
            </div>

            <div className="insight-footer">
              <BrainCircuit size={17} />
              <span>Behavioral insights from customer analytics</span>
            </div>
          </div>
        </section>

        <section className="panel priority-panel">
          <div className="panel-heading priority-heading">
            <div>
              <span className="panel-eyebrow">RETENTION MANAGEMENT</span>
              <h2>Priority Customers</h2>
              <p>Customers with the highest retention priority scores</p>
            </div>

            <div className="priority-badge">
              <Target size={17} />
              Top Priority
            </div>
          </div>

          <div className="table-toolbar">
            <div className="table-search">
              <Search size={17} />

              <input
                type="text"
                placeholder="Search customer ID..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>

            <div className="filter-select">
              <ShieldAlert size={16} />

              <select
                value={riskFilter}
                onChange={(e) => setRiskFilter(e.target.value)}
              >
                <option value="All">All Risk Levels</option>
                <option value="High">High Risk</option>
                <option value="Medium">Medium Risk</option>
                <option value="Low">Low Risk</option>
              </select>

              <ChevronDown size={15} />
            </div>
          </div>

          <div className="table-wrapper">
            <table className="priority-table">
              <thead>
                <tr>
                  <th>Customer ID</th>
                  <th>Churn Probability</th>
                  <th>Risk Level</th>
                  <th>Customer Value</th>
                  <th>Priority Score</th>
                </tr>
              </thead>

              <tbody>
                {filteredCustomers.map((customer) => (
                  <tr key={customer.customer_id}>
                    <td>
                      <div className="customer-id">
                        <div className="customer-avatar">
                          <Users size={17} />
                        </div>

                        <strong>#{customer.customer_id}</strong>
                      </div>
                    </td>

                    <td>
                      <div className="probability-cell">
                        <strong>
                          {Number(customer.churn_probability).toFixed(2)}%
                        </strong>

                        <div className="mini-progress">
                          <div
                            className={`mini-progress-fill ${getRiskClass(customer.risk_level)}`}
                            style={{
                              width: `${Math.min(
                                100,
                                Math.max(0, Number(customer.churn_probability))
                              )}%`
                            }}
                          />
                        </div>
                      </div>
                    </td>

                    <td>
                      <span className={`risk-badge ${getRiskClass(customer.risk_level)}`}>
                        <span className="badge-dot" />
                        {customer.risk_level}
                      </span>
                    </td>

                    <td className="currency-cell">
                      <IndianRupee size={15} />
                      {Number(customer.customer_value).toLocaleString("en-IN", {
                        maximumFractionDigits: 2
                      })}
                    </td>

                    <td>
                      <strong className="priority-score">
                        {Number(customer.priority_score).toLocaleString("en-IN", {
                          maximumFractionDigits: 2
                        })}
                      </strong>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>

            {filteredCustomers.length === 0 && (
              <div className="empty-state">
                <Search size={30} />
                <p>No customers found for this filter.</p>
              </div>
            )}
          </div>

          <div className="table-footer">
            <span>
              Showing {filteredCustomers.length} of {priorityCustomers.length} priority customers
            </span>

            <span className="table-source">
              <Database size={14} />
              Live Backend Data
            </span>
          </div>
        </section>

        <footer className="dashboard-footer">
          <div>
            <BrainCircuit size={17} />
            <span>Customer Churn Analytics Platform</span>
          </div>

          <span>Powered by XGBoost Machine Learning</span>
        </footer>
      </main>
    </div>
  );
}

export default App;

