# Քայլ 7. Chatbot
# Ելք՝ գրել exit (կամ ուղղակի դատարկ Enter)
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import common

# Յուրաքանչյուր intent-ի համար պատրաստի պատասխան
REPLIES = {
    "Refund_not_showing_up": "Refunds can take up to 5 working days to appear. If it has been longer, please contact the merchant and then our support team.",
    "activate_my_card": "To activate your card, open the app, go to Cards and tap Activate, or make a first chip-and-PIN payment.",
    "age_limit": "You must be at least 18 years old to open an account.",
    "apple_pay_or_google_pay": "Yes, you can add your card to Apple Pay or Google Pay from the Cards section of the app.",
    "atm_support": "You can withdraw cash at any ATM that accepts your card network. Use the app to find the nearest ATM.",
    "automatic_top_up": "You can turn on automatic top-up in the app: Account > Top up > Automatic top-up.",
    "balance_not_updated_after_bank_transfer": "Bank transfers can take 1-3 working days. If your balance is still not updated, please contact support with the transfer receipt.",
    "balance_not_updated_after_cheque_or_cash_deposit": "Cheque and cash deposits can take a few working days to be credited. If it takes longer, please contact support.",
    "beneficiary_not_allowed": "The transfer to this beneficiary was blocked. Please check the beneficiary details or contact support for help.",
    "cancel_transfer": "A transfer can be cancelled only while it is still pending. Open the transaction in the app and tap Cancel.",
    "card_about_to_expire": "A new card is sent automatically before the old one expires. You can also order it in the app.",
    "card_acceptance": "Your card is accepted at millions of merchants worldwide that take our card network.",
    "card_arrival": "Cards usually arrive within 7 working days. You can track the delivery in the app.",
    "card_delivery_estimate": "Standard delivery takes 3-7 working days. Express delivery is available for a fee.",
    "card_linking": "To link your card, open the app, go to Cards > Add card and follow the steps.",
    "card_not_working": "Please check that the card is activated and not frozen. If it still does not work, contact support or order a replacement.",
    "card_payment_fee_charged": "Some card payments (for example in foreign currency) may have a fee. Check the transaction details in the app.",
    "card_payment_not_recognised": "If you do not recognise a card payment, freeze your card in the app right away and contact support.",
    "card_payment_wrong_exchange_rate": "We use the exchange rate of the payment network on the day of the payment. Please send us the transaction details if you think it is wrong.",
    "card_swallowed": "If an ATM kept your card, please freeze it in the app and order a replacement.",
    "cash_withdrawal_charge": "Cash withdrawals are free up to your monthly limit. After that a small fee may apply.",
    "cash_withdrawal_not_recognised": "If you do not recognise a withdrawal, freeze your card immediately and contact support.",
    "change_pin": "You can change your PIN in the app: Cards > Card details > Change PIN, or at any ATM.",
    "compromised_card": "Freeze your card in the app immediately and order a new one. Our team will help you check recent transactions.",
    "contactless_not_working": "Try a chip-and-PIN payment first, as this resets contactless. If it still fails, order a new card.",
    "country_support": "Our service is available in most European countries and the UK. See the full list in the app.",
    "declined_card_payment": "A payment may be declined because of low balance, a wrong PIN or a security check. Please check your balance and try again.",
    "declined_cash_withdrawal": "A withdrawal can be declined because of limits or insufficient funds. Please check your limits in the app.",
    "declined_transfer": "A transfer can be declined for security reasons or wrong details. Please check the details and try again.",
    "direct_debit_payment_not_recognised": "If you do not recognise a direct debit, contact support and we will help you cancel and dispute it.",
    "disposable_card_limits": "Disposable virtual cards have a single-use limit that you can see when creating the card.",
    "edit_personal_details": "You can update your personal details in the app under Profile > Personal details.",
    "exchange_charge": "Currency exchange is free up to a monthly limit. After that a small percentage fee applies.",
    "exchange_rate": "We use the real market exchange rate. You can see the current rate in the app before you exchange.",
    "exchange_via_app": "Yes, you can exchange currencies in the app: open Accounts and tap Exchange.",
    "extra_charge_on_statement": "Please check the transaction details in the app. If you still see an unexpected charge, contact support.",
    "failed_transfer": "A failed transfer is returned to your account automatically. If you do not see the money, please contact support.",
    "fiat_currency_support": "We support many major currencies. See the full list in the app under Exchange.",
    "get_disposable_virtual_card": "Open the app, go to Cards > Add new > Disposable virtual card.",
    "get_physical_card": "You can order a physical card in the app under Cards > Order a card.",
    "getting_spare_card": "You can order a spare card in the app under Cards > Add new card.",
    "getting_virtual_card": "A virtual card can be created instantly in the app under Cards > Add new > Virtual card.",
    "lost_or_stolen_card": "Freeze your card in the app immediately, then order a replacement.",
    "lost_or_stolen_phone": "Log out of the app from another device or contact support so we can protect your account.",
    "order_physical_card": "You can order a physical card in the app under Cards > Order a card.",
    "passcode_forgotten": "Tap 'Forgot passcode' on the login screen and follow the steps to set a new one.",
    "pending_card_payment": "Card payments stay pending until the merchant completes them, usually 1-3 working days.",
    "pending_cash_withdrawal": "A cash withdrawal may stay pending for a few days before it is completed.",
    "pending_top_up": "Top-ups can stay pending for a short time while they are being verified.",
    "pending_transfer": "A pending transfer usually completes within 1-3 working days.",
    "pin_blocked": "Your PIN is blocked after too many wrong attempts. You can unblock it in the app under Cards > Card details.",
    "receiving_money": "Share your account details (IBAN) with the sender. Incoming transfers usually arrive within 1-2 working days.",
    "request_refund": "To request a refund, first contact the merchant. If they do not help, we can open a dispute for you.",
    "reverted_card_payment?": "A reverted payment means the merchant cancelled it. The money returns to your account within a few days.",
    "supported_cards_and_currencies": "We support Visa and Mastercard cards and many currencies. See the full list in the app.",
    "terminate_account": "We are sorry to see you go. To close your account, please contact support from the app.",
    "top_up_by_bank_transfer_charge": "Top-ups by bank transfer are usually free. Your own bank may charge a fee.",
    "top_up_by_card_charge": "Top-ups by card may have a small fee. You can see it before you confirm the top-up.",
    "top_up_by_cash_or_cheque": "You can top up by cash or cheque at supported partner locations. See the details in the app.",
    "top_up_failed": "A top-up can fail because of wrong card details or a bank decline. Please try another method.",
    "top_up_limits": "Top-up limits depend on your verification level. You can see them in the app under Top up.",
    "top_up_reverted": "A top-up can be reverted if the bank rejects it. The money returns to the original source.",
    "topping_up_by_card": "To top up by card, open the app, tap Top up and choose Card.",
    "transaction_charged_twice": "Sometimes one of the two charges is only a pending hold and disappears. If both stay, please contact support.",
    "transfer_fee_charged": "Some transfers have a fee depending on the currency and country. You can see the fee before you confirm.",
    "transfer_into_account": "To add money, use the Top up option and choose a bank transfer. You will see our account details.",
    "transfer_not_received_by_recipient": "Transfers can take 1-3 working days. If the recipient still has not received it, please contact support with the receipt.",
    "transfer_timing": "Domestic transfers are usually instant, international transfers take 1-3 working days.",
    "unable_to_verify_identity": "Please make sure the photos are clear and the document is valid. You can try again or contact support.",
    "verify_my_identity": "Open the app, tap Verify identity and follow the steps. You will need an ID and a selfie.",
    "verify_source_of_funds": "Please upload documents that show where your money comes from, for example payslips or bank statements.",
    "verify_top_up": "Some top-ups need an extra check. Follow the verification steps shown in the app.",
    "virtual_card_not_working": "Please check the card details and that the card is not frozen. If it still fails, create a new virtual card.",
    "visa_or_mastercard": "Both Visa and Mastercard are available. You can choose when ordering the card.",
    "why_verify_identity": "We verify identity to keep your money safe and to follow financial regulations.",
    "wrong_amount_of_cash_received": "If the ATM gave you the wrong amount, contact support with the date, time and ATM location.",
    "wrong_exchange_rate_for_cash_withdrawal": "Exchange rates for cash withdrawals come from the card network. Please send us the transaction details to check.",
}

THRESHOLD = 0.35  # եթե վստահությունը ցածր է՝ chatbot-ը չի հասկանում

nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
lemmatizer = WordNetLemmatizer()

def clean(text):
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = word_tokenize(text, preserve_line=True)  # NLTK tokenization
    return " ".join(lemmatizer.lemmatize(t) for t in tokens)

# Մոդելի ուսուցում (մի քանի վայրկյան)
train, _ = common.load_data()
vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
X = vectorizer.fit_transform(train["text_clean"])
model = LogisticRegression(C=20, max_iter=1000).fit(X, train["category"])

def answer(question):
    probs = model.predict_proba(vectorizer.transform([clean(question)]))[0]
    best = probs.argmax()
    intent, confidence = model.classes_[best], probs[best]
    if confidence < THRESHOLD:
        return intent, confidence, "Sorry, I did not understand. Could you rephrase your question?"
    return intent, confidence, REPLIES[intent]

if __name__ == "__main__":
    print("Banking chatbot (գրեք հարցը անգլերեն, ելքի համար՝ exit)")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("", "exit", "quit"):
            print("Bye!")
            break
        intent, conf, reply = answer(q)
        print(f"[intent: {intent} | confidence: {conf:.2f}]")
        print("Bot:", reply)
