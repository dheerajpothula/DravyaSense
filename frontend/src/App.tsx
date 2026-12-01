import { Routes, Route } from 'react-router-dom'
import Landing from './pages/Landing'
import Dashboard from './pages/Dashboard'
import { DashboardHome } from './pages/Dashboard'
import DatasetsPage from './pages/datasets/DatasetsPage'
import DataExplorerPage from './pages/datasets/DataExplorerPage'
import PreprocessingPage from './pages/preprocessing/PreprocessingPage'
import PCAPage from './pages/pca/PCAPage'
import TSNEPage from './pages/tsne/TSNEPage'
import ComparePage from './pages/compare/ComparePage'
import EvaluationPage from './pages/evaluation/EvaluationPage'
import HistoryPage from './pages/history/HistoryPage'
import InsightsPage from './pages/insights/InsightsPage'
import ScrollToTop from './components/ScrollToTop'

function App() {
  return (
    <>
      <ScrollToTop />
      <Routes>
      {/* Public landing page */}
      <Route path="/" element={<Landing />} />

      {/* Application workspace — Dashboard is the layout shell */}
      <Route path="/dashboard" element={<Dashboard />}>
        {/* Default child — overview */}
        <Route index element={<DashboardHome />} />

        {/* Module routes */}
        <Route path="datasets"   element={<DatasetsPage />} />
        <Route path="explorer"   element={<DataExplorerPage />} />
        <Route path="preprocess" element={<PreprocessingPage />} />
        <Route path="pca"        element={<PCAPage />} />
        <Route path="tsne"       element={<TSNEPage />} />
        <Route path="compare"    element={<ComparePage />} />
        <Route path="evaluation" element={<EvaluationPage />} />
        <Route path="history"    element={<HistoryPage />} />
        <Route path="insights"   element={<InsightsPage />} />
        {/* <Route path="settings"   element={<SettingsPage />} /> */}
      </Route>
    </Routes>
    </>
  )
}

export default App
