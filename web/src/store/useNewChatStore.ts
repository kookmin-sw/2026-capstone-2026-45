import { create } from "zustand";

interface NewChatState {
	targetDoc: number | null;
	sourceDocs: number[];
	stockTicker: string | null;
	setTargetDoc: (id: number | null) => void;
	setSourceDocs: (ids: number[] | ((prev: number[]) => number[])) => void;
	setStockTicker: (ticker: string | null) => void;
	reset: () => void;
}

export const useNewChatStore = create<NewChatState>((set) => ({
	targetDoc: null,
	sourceDocs: [],
	stockTicker: null,
	setTargetDoc: (targetDoc) => set({ targetDoc }),
	setSourceDocs: (sourceDocs) =>
		set((state) => ({
			sourceDocs:
				typeof sourceDocs === "function"
					? sourceDocs(state.sourceDocs)
					: sourceDocs,
		})),
	setStockTicker: (stockTicker) => set({ stockTicker }),
	reset: () => set({ targetDoc: null, sourceDocs: [], stockTicker: null }),
}));
