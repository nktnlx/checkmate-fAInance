import { createGateway } from "./gateway";
import { IndexToolRunner } from "./storage/index-tool-runner";
import { initUi } from "./ui";

const storage = new IndexToolRunner();
const backend = createGateway(storage);

initUi(backend);
