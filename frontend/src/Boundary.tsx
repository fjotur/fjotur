// One screen that cannot be drawn takes nothing else with it: `instead` stands in its place, and the rest of the page goes on.
import { Component, type ReactNode } from "react";
import { useTranslation } from "react-i18next";

export class Boundary extends Component<{ instead: ReactNode; children: ReactNode }, { broke: boolean }> {
  state = { broke: false };
  static getDerivedStateFromError() {
    return { broke: true };
  }
  render() {
    return this.state.broke ? this.props.instead : this.props.children;
  }
}

export function Broke() {
  const { t } = useTranslation();
  return (
    <main className="page">
      <div className="stack" role="alert">
        <p>{t("broke")}</p>
        <div className="row"><button type="button" className="primary" onClick={() => location.reload()}>{t("reload")}</button></div>
      </div>
    </main>
  );
}
