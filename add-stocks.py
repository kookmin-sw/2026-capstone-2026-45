import asyncio
import FinanceDataReader as fdr
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession
from llm2doc.server import lifespan
from llm2doc.entity import Stock

async def main():
    print("Fetching tickers from KRX (KOSPI only)...")
    try:
        krx_df = fdr.StockListing('KRX')
        kospi_df = krx_df[krx_df['Market'] == 'KOSPI'].copy()
        print(f"Found {len(kospi_df)} KOSPI stocks.")
    except Exception as e:
        print(f"Failed to fetch tickers: {e}")
        return

    async with lifespan() as state:
        db = state["db"]
        try:
            async with AsyncSession(db) as sess:
                async with sess.begin():
                    print("Deleting existing stocks...")
                    await sess.execute(delete(Stock))
                    
                    print("Inserting new stocks...")
                    stocks_to_add = [
                        Stock(stock_ticker=row['Code'], stock_name=row['Name'])
                        for _, row in kospi_df.iterrows()
                    ]
                    sess.add_all(stocks_to_add)
                
                await sess.commit()
            print("Successfully populated 'stock' table.")
        except Exception as e:
            print(f"An error occurred during DB population: {e}")

if __name__ == "__main__":
    asyncio.run(main())
